"""Stage 3: Deterministically select 40,000 English SpeechFake clips and download them via cached ZIP Central Directories."""

from __future__ import annotations

import argparse
import io
import struct
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx2 as httpx
import pandas as pd
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

BASE_URL = "https://modelscope.cn/datasets/inclusionAI/SPEECHFAKE/resolve/master"
LABEL_MAP = {"bonafide": "real", "spoof": "fake"}

ARCHIVES = {
    "VCTK": {
        "parts": ["Real/VCTK-Corpus.zip"],
        "cd_part": "Real/VCTK-Corpus.zip",
        "cd_off": 2495712431,
        "cd_size": 3013773,
        "strip_prefix": "Real/",
    },
    "LibriTTS": {
        "parts": ["Real/LibriTTS.zip"],
        "cd_part": "Real/LibriTTS.zip",
        "cd_off": 4592867004,
        "cd_size": 4153645,
        "strip_prefix": "Real/",
    },
    "CommonVoice": {
        "parts": ["Real/CommonVoice.zip"],
        "cd_part": "Real/CommonVoice.zip",
        "cd_off": 20591270301,
        "cd_size": 23346274,
        "strip_prefix": "Real/",
    },
    "BD": {
        "parts": [
            "BD/BD.z01",
            "BD/BD.z02",
            "BD/BD.z03",
            "BD/BD.z04",
            "BD/BD.z05",
            "BD/BD.z06",
            "BD/BD.zip",
        ],
        "cd_part": "BD/BD.zip",
        "cd_off": 17413384096,
        "cd_size": 341236398,
        "strip_prefix": "",
    },
}

_THREAD_LOCAL = threading.local()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select and download 40,000 English SpeechFake clips.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on downloads for smoke testing")
    parser.add_argument("--workers", type=int, default=10, help="Concurrent download threads")
    parser.add_argument("--select-only", action="store_true", help="Only generate selection CSV without downloading")
    return parser.parse_args()


def get_thread_client() -> httpx.Client:
    client = getattr(_THREAD_LOCAL, "client", None)
    if client is None:
        client = httpx.Client(follow_redirects=True, timeout=60.0)
        _THREAD_LOCAL.client = client
    return client


def extract_utterance_stem(rel_path: str) -> str:
    stem = Path(rel_path).stem
    if "@" in stem:
        stem = stem.split("@")[-1]
    return stem


def build_selection(meta_dir: Path, real_target: int, fake_target: int, seed: int, logger) -> pd.DataFrame:
    """Create reproducible 40,000-clip selection keeping clean read speech smaller and stratifying BD streams."""
    # Real allocation: 70% CommonVoice (varied mics), 15% LibriTTS, 15% VCTK
    cv_n = int(round(real_target * 0.70))
    lt_n = int(round(real_target * 0.15))
    vctk_n = real_target - cv_n - lt_n
    real_plan = {"CommonVoice": cv_n, "LibriTTS": lt_n, "VCTK": vctk_n}

    real_frames = []
    for idx, (src, count) in enumerate(real_plan.items()):
        df = pd.read_csv(meta_dir / "Real" / f"{src}.csv")
        en = df[df["language"].astype(str).str.strip().str.lower() == "en"].copy()
        en = en.sort_values("file").reset_index(drop=True)
        picked = en.sample(n=min(count, len(en)), random_state=seed + idx).copy()
        picked["archive"] = src
        picked["corpus"] = src
        picked["source_csv"] = f"Real/{src}.csv"
        real_frames.append(picked)

    # Fake allocation: evenly stratified across all 30 English BD CSVs (keeping TTS & VC separate)
    bd_csvs = sorted((meta_dir / "BD").glob("*.csv"))
    en_bd = []
    for p in bd_csvs:
        df = pd.read_csv(p)
        en = df[df["language"].astype(str).str.strip().str.lower() == "en"].copy()
        if len(en) > 0:
            en = en.sort_values("file").reset_index(drop=True)
            en["archive"] = "BD"
            en["corpus"] = "BD"
            en["source_csv"] = f"BD/{p.name}"
            en_bd.append(en)

    n_streams = len(en_bd)
    base_per_stream = fake_target // n_streams
    rem = fake_target % n_streams
    fake_frames = []
    for idx, df in enumerate(en_bd):
        take = base_per_stream + (1 if idx < rem else 0)
        picked = df.sample(n=min(take, len(df)), random_state=seed + 100 + idx).copy()
        fake_frames.append(picked)

    selected = pd.concat(real_frames + fake_frames, ignore_index=True)
    selected["original_label"] = selected["label"]
    selected["normalized_label"] = selected["label"].map(LABEL_MAP)
    selected["utterance_stem"] = selected["file"].apply(extract_utterance_stem)
    selected["selection_seed"] = seed

    logger.info(
        f"Selection built: total={len(selected):,} | "
        f"real={(selected['normalized_label'] == 'real').sum():,} {real_plan} | "
        f"fake={(selected['normalized_label'] == 'fake').sum():,} across {n_streams} BD streams"
    )
    return selected


def parse_zip64_extra(extra: bytes, comp_size: int, uncomp_size: int, offset: int, disk_num: int) -> tuple[int, int, int, int]:
    pos = 0
    while pos + 4 <= len(extra):
        tag, sz = struct.unpack_from("<HH", extra, pos)
        pos += 4
        if tag == 0x0001:
            e_pos = pos
            if uncomp_size == 0xFFFFFFFF and e_pos + 8 <= pos + sz:
                uncomp_size = struct.unpack_from("<Q", extra, e_pos)[0]
                e_pos += 8
            if comp_size == 0xFFFFFFFF and e_pos + 8 <= pos + sz:
                comp_size = struct.unpack_from("<Q", extra, e_pos)[0]
                e_pos += 8
            if offset == 0xFFFFFFFF and e_pos + 8 <= pos + sz:
                offset = struct.unpack_from("<Q", extra, e_pos)[0]
                e_pos += 8
            if disk_num == 0xFFFF and e_pos + 4 <= pos + sz:
                disk_num = struct.unpack_from("<I", extra, e_pos)[0]
            break
        pos += sz
    return comp_size, uncomp_size, offset, disk_num


def index_needed_entries(cd_path: Path, needed_names: set[str]) -> dict[str, tuple[int, int, int, int, int]]:
    data = cd_path.read_bytes()
    found: dict[str, tuple[int, int, int, int, int]] = {}
    pos = 0
    n = len(data)
    while pos + 46 <= n:
        if data[pos:pos + 4] != b"PK\x01\x02":
            break
        method, _, _, _, comp_sz, uncomp_sz, fn_len, ex_len, cm_len, disk_num, _, _, local_off = struct.unpack_from(
            "<HHHIIIHHHHHII", data, pos + 10
        )
        fn_start = pos + 46
        ex_start = fn_start + fn_len
        pos = ex_start + ex_len + cm_len
        if fn_len == 0:
            continue
        fn = data[fn_start:ex_start].decode("utf-8", errors="replace")
        if fn in needed_names:
            if 0xFFFFFFFF in (comp_sz, uncomp_sz, local_off) or disk_num == 0xFFFF:
                extra = data[ex_start:ex_start + ex_len]
                comp_sz, uncomp_sz, local_off, disk_num = parse_zip64_extra(
                    extra, comp_sz, uncomp_sz, local_off, disk_num
                )
            found[fn] = (disk_num, local_off, comp_sz, uncomp_sz, method)
            if len(found) == len(needed_names):
                break
    return found


def fetch_zip_member_with_retry(parts: list[str], entry: tuple[int, int, int, int, int], max_retries: int = 4) -> bytes:
    disk_num, local_off, comp_sz, _, method = entry
    part_url = f"{BASE_URL}/{parts[disk_num]}"
    fetch_len = 30 + 256 + comp_sz + 128

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            client = get_thread_client()
            resp = client.get(part_url, headers={"Range": f"bytes={local_off}-{local_off + fetch_len - 1}"})
            if resp.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {resp.status_code} reading {parts[disk_num]}@{local_off}")
            buf = resp.content
            if buf[:4] != b"PK\x03\x04":
                raise RuntimeError(f"Invalid local header at {parts[disk_num]}@{local_off}")
            l_fn_len, l_ex_len = struct.unpack_from("<HH", buf, 26)
            data_start = 30 + l_fn_len + l_ex_len
            comp_data = buf[data_start:data_start + comp_sz]
            if len(comp_data) < comp_sz and disk_num + 1 < len(parts):
                rem = comp_sz - len(comp_data)
                next_url = f"{BASE_URL}/{parts[disk_num + 1]}"
                r2 = client.get(next_url, headers={"Range": f"bytes=0-{rem - 1}"})
                if r2.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r2.status_code} reading overflow {parts[disk_num + 1]}")
                comp_data += r2.content[:rem]

            if method == 0:
                return comp_data
            if method == 8:
                return zlib.decompress(comp_data, -15)
            raise RuntimeError(f"Unsupported ZIP compression method {method}")
        except Exception as exc:
            last_exc = exc
            # Reset thread-local client on socket reset
            try:
                _THREAD_LOCAL.client.close()
            except Exception:
                pass
            _THREAD_LOCAL.client = None
            time.sleep(min(8.0, 0.75 * (2 ** attempt)))
    raise RuntimeError(f"Exhausted {max_retries} retries: {last_exc}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_select_download", cfg["paths"]["logs_dir"])

    sf_cfg = cfg["targets"]["datasets"]["speechfake"]
    real_target = int(sf_cfg["real_target_clips"])
    fake_target = int(sf_cfg["fake_target_clips"])

    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    manifests_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = raw_dir / "speechfake_metadata" / "extracted" / "metadata"
    cd_cache = raw_dir / "speechfake_metadata" / "cd_cache"
    out_root = raw_dir / "speechfake_40k"
    out_root.mkdir(parents=True, exist_ok=True)

    sel_path = manifests_dir / "speechfake_selected_ids.csv"
    if sel_path.exists():
        logger.info(f"Loading existing reproducible selection: {sel_path}")
        selected_df = pd.read_csv(sel_path)
    else:
        selected_df = build_selection(meta_dir, real_target, fake_target, seed, logger)
        selected_df.to_csv(sel_path, index=False)
        logger.info(f"Saved selection IDs ({len(selected_df):,} rows) -> {sel_path}")

    if args.select_only:
        logger.info("--select-only set; exiting without downloading audio.")
        return

    work_df = selected_df.head(args.limit).copy() if args.limit else selected_df.copy()
    logger.info(f"Indexing {len(work_df):,} target paths against cached Central Directories...")

    entry_map: dict[tuple[str, str], tuple[int, int, int, int, int]] = {}
    for archive_name, grp in work_df.groupby("archive"):
        spec = ARCHIVES[archive_name]
        cd_path = cd_cache / f"{archive_name}.cd.bin"
        if not cd_path.exists():
            raise FileNotFoundError(f"Missing Central Directory cache: {cd_path}")
        prefix = spec["strip_prefix"]
        zip_names = {
            (f[len(prefix):] if prefix and f.startswith(prefix) else f)
            for f in grp["file"].tolist()
        }
        found = index_needed_entries(cd_path, zip_names)
        logger.info(f"Archive {archive_name}: matched {len(found):,}/{len(zip_names):,} entries")
        for zname, meta in found.items():
            entry_map[(archive_name, zname)] = meta

    # Resume check: skip files already written and readable with soundfile.info
    todo_rows = []
    skipped_existing = 0
    for row in work_df.to_dict(orient="records"):
        dest = out_root / row["file"]
        if dest.exists() and dest.stat().st_size > 44:
            try:
                info = sf.info(dest)
                if info.frames > 0:
                    skipped_existing += 1
                    continue
            except Exception:
                pass
        todo_rows.append(row)

    logger.info(f"Resume check: already valid={skipped_existing:,}, remaining to download={len(todo_rows):,}")

    downloaded = 0
    failed = 0

    def download_one(row: dict) -> bool:
        archive_name = row["archive"]
        spec = ARCHIVES[archive_name]
        prefix = spec["strip_prefix"]
        rel_csv = row["file"]
        zname = rel_csv[len(prefix):] if prefix and rel_csv.startswith(prefix) else rel_csv
        entry = entry_map.get((archive_name, zname))
        if entry is None:
            return False
        dest = out_root / rel_csv
        dest.parent.mkdir(parents=True, exist_ok=True)
        wav_bytes = fetch_zip_member_with_retry(spec["parts"], entry)
        info = sf.info(io.BytesIO(wav_bytes))
        if info.frames <= 0:
            raise RuntimeError(f"Zero-frame WAV: {rel_csv}")
        tmp = dest.with_suffix(".wav.part")
        tmp.write_bytes(wav_bytes)
        tmp.replace(dest)
        return True

    if todo_rows:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(download_one, r) for r in todo_rows]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="SpeechFake 40k"):
                try:
                    if fut.result():
                        downloaded += 1
                    else:
                        failed += 1
                except Exception as exc:
                    failed += 1
                    logger.warning(f"Failed clip: {exc}")

    logger.info(
        f"Done: existing_valid={skipped_existing:,}, newly_downloaded={downloaded:,}, failed={failed:,}. "
        f"Log saved to: {log_path}"
    )


if __name__ == "__main__":
    main()
