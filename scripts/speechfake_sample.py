"""Stage 2 (Part B2): Download a balanced ~1,000-clip English sample from SpeechFake via ZIP Range extraction."""

from __future__ import annotations

import argparse
import io
import json
import struct
import sys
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a 1,000-clip English sample from SpeechFake.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--total-clips", type=int, default=None, help="Override total sample clips")
    return parser.parse_args()


def ensure_cd_cached(name: str, spec: dict, cache_dir: Path, logger) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cd_path = cache_dir / f"{name}.cd.bin"
    expected = spec["cd_size"]
    if cd_path.exists() and cd_path.stat().st_size == expected:
        logger.info(f"Using cached Central Directory: {cd_path} ({expected:,} bytes)")
        return cd_path

    url = f"{BASE_URL}/{spec['cd_part']}"
    start = spec["cd_off"]
    end = start + expected - 1
    logger.info(f"Fetching Central Directory for {name} ({expected / 1e6:.2f} MB)...")
    tmp = cd_path.with_suffix(".part")
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as resp:
            if resp.status_code not in (200, 206):
                raise RuntimeError(f"CD fetch failed for {name}: HTTP {resp.status_code}")
            with tmp.open("wb") as handle, tqdm(
                total=expected, unit="B", unit_scale=True, desc=f"{name} CD"
            ) as pbar:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    handle.write(chunk)
                    pbar.update(len(chunk))
    tmp.replace(cd_path)
    return cd_path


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
    """Scan a Central Directory file and return metadata only for needed_names."""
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


def fetch_zip_member(client: httpx.Client, parts: list[str], entry: tuple[int, int, int, int, int]) -> bytes:
    disk_num, local_off, comp_sz, uncomp_sz, method = entry
    part_url = f"{BASE_URL}/{parts[disk_num]}"
    # Fetch local header + compressed payload (+ small margin for variable extra field)
    fetch_len = 30 + 256 + comp_sz + 128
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
        # Entry spans into the next split archive volume
        rem = comp_sz - len(comp_data)
        next_url = f"{BASE_URL}/{parts[disk_num + 1]}"
        r2 = client.get(next_url, headers={"Range": f"bytes=0-{rem - 1}"})
        comp_data += r2.content[:rem]

    if method == 0:
        return comp_data
    if method == 8:
        return zlib.decompress(comp_data, -15)
    raise RuntimeError(f"Unsupported ZIP compression method {method}")


def sample_metadata(meta_dir: Path, total_clips: int, seed: int, logger) -> pd.DataFrame:
    real_target = total_clips // 2
    fake_target = total_clips - real_target

    real_targets = {
        "CommonVoice": int(real_target * 0.6),
        "LibriTTS": int(real_target * 0.2),
        "VCTK": real_target - int(real_target * 0.6) - int(real_target * 0.2),
    }
    real_frames = []
    for src, count in real_targets.items():
        df = pd.read_csv(meta_dir / "Real" / f"{src}.csv")
        df = df[df["language"] == "en"].copy()
        df["archive"] = src
        real_frames.append(df.sample(n=min(count, len(df)), random_state=seed))

    bd_csvs = sorted((meta_dir / "BD").glob("*.csv"))
    en_bd_frames = []
    for p in bd_csvs:
        df = pd.read_csv(p)
        df = df[df["language"] == "en"].copy()
        if len(df) > 0:
            df["archive"] = "BD"
            df["source_csv"] = p.name
            en_bd_frames.append(df)

    per_gen = max(1, fake_target // len(en_bd_frames))
    sampled_bd = []
    for idx, df in enumerate(en_bd_frames):
        take = min(per_gen + (1 if idx < (fake_target % len(en_bd_frames)) else 0), len(df))
        sampled_bd.append(df.sample(n=take, random_state=seed + idx))

    combined = pd.concat(real_frames + sampled_bd, ignore_index=True)
    logger.info(
        f"Sampled {len(combined)} metadata rows "
        f"(bonafide={(combined['label'] == 'bonafide').sum()}, spoof={(combined['label'] == 'spoof').sum()}, "
        f"BD models={combined[combined['archive'] == 'BD']['source_csv'].nunique()})"
    )
    return combined


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = cfg["project"]["seed"]
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_sample", cfg["paths"]["logs_dir"])

    total_clips = args.total_clips or cfg["targets"]["sample_clips_per_dataset"]
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    meta_dir = raw_dir / "speechfake_metadata" / "extracted" / "metadata"
    cd_cache = raw_dir / "speechfake_metadata" / "cd_cache"
    sample_root = raw_dir / "speechfake_sample"
    sample_root.mkdir(parents=True, exist_ok=True)

    df = sample_metadata(meta_dir, total_clips, seed, logger)

    # Index needed ZIP entries per archive
    entry_map: dict[tuple[str, str], tuple[int, int, int, int, int]] = {}
    for archive_name, grp in df.groupby("archive"):
        spec = ARCHIVES[archive_name]
        cd_path = ensure_cd_cached(archive_name, spec, cd_cache, logger)
        prefix = spec["strip_prefix"]
        zip_names = {
            (f[len(prefix):] if prefix and f.startswith(prefix) else f)
            for f in grp["file"].tolist()
        }
        found = index_needed_entries(cd_path, zip_names)
        logger.info(f"Archive {archive_name}: matched {len(found)}/{len(zip_names)} paths in Central Directory")
        for zname, meta in found.items():
            entry_map[(archive_name, zname)] = meta

    records = []
    errors = 0
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        def worker(row_dict: dict) -> dict | None:
            archive_name = row_dict["archive"]
            spec = ARCHIVES[archive_name]
            prefix = spec["strip_prefix"]
            rel_csv = row_dict["file"]
            zname = rel_csv[len(prefix):] if prefix and rel_csv.startswith(prefix) else rel_csv
            entry = entry_map.get((archive_name, zname))
            if not entry:
                return None
            dest = sample_root / rel_csv
            dest.parent.mkdir(parents=True, exist_ok=True)
            wav_bytes = fetch_zip_member(client, spec["parts"], entry)
            dest.write_bytes(wav_bytes)
            info = sf.info(io.BytesIO(wav_bytes))
            return {
                "file_path": str(dest),
                "csv_file": rel_csv,
                "label": row_dict["label"],
                "generator": row_dict["generator"],
                "model": row_dict["model"],
                "speaker": str(row_dict["speaker"]),
                "language": row_dict["language"],
                "archive": archive_name,
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "frames": info.frames,
                "duration_sec": round(info.duration, 4),
                "subtype": info.subtype,
                "format": info.format,
            }

        rows = df.to_dict(orient="records")
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, r) for r in rows]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="SpeechFake sample"):
                try:
                    res = fut.result()
                    if res is not None:
                        records.append(res)
                    else:
                        errors += 1
                except Exception as exc:
                    errors += 1
                    logger.warning(f"Failed clip fetch: {exc}")

    summary_path = sample_root / "sample_inspection.json"
    summary_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    logger.info(f"Extracted {len(records)} SpeechFake sample clips (errors/missed={errors}). Summary: {summary_path}")
    logger.info(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
