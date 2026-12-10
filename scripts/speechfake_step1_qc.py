"""SpeechFake Cleaning Step 1: Quality Control, Active-RMS Normalization (-23 dBFS, -1 dBFS ceiling), and Same-Stream Refill."""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import struct
import sys
import threading
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx2 as httpx
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

BASE_URL = "https://modelscope.cn/datasets/inclusionAI/SPEECHFAKE/resolve/master"
LABEL_MAP = {"bonafide": "real", "spoof": "fake"}
GENUINE_SPEAKER_RE = re.compile(r"^(LT|VC)\d+$")
PRESET_SPEAKER_RE = re.compile(r"^TTS\d+$")

TARGET_RMS_DB = -23.0
PEAK_CEILING_DB = -1.0
PEAK_CEILING_AMP = 10.0 ** (PEAK_CEILING_DB / 20.0)  # ~0.89125
SILENCE_THRESH_DB = -50.0
SILENCE_THRESH_AMP = 10.0 ** (SILENCE_THRESH_DB / 20.0)
MAX_CLIP_FRAC = 0.005  # > 0.5% saturated samples
MIN_POST_TRIM_SEC = 1.0
HOP_SAMPLES = 160  # 10 ms at 16 kHz

ARCHIVES = {
    "VCTK": {
        "parts": ["Real/VCTK-Corpus.zip"],
        "strip_prefix": "Real/",
    },
    "LibriTTS": {
        "parts": ["Real/LibriTTS.zip"],
        "strip_prefix": "Real/",
    },
    "CommonVoice": {
        "parts": ["Real/CommonVoice.zip"],
        "strip_prefix": "Real/",
    },
    "BD": {
        "parts": [f"BD/BD.z0{i}" for i in range(1, 7)] + ["BD/BD.zip"],
        "strip_prefix": "",
    },
}

_THREAD_LOCAL = threading.local()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpeechFake Step 1: QC, normalization, and same-stream refill.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent download threads for refill")
    return parser.parse_args()


def get_thread_client() -> httpx.Client:
    client = getattr(_THREAD_LOCAL, "client", None)
    if client is None:
        client = httpx.Client(follow_redirects=True, timeout=60.0)
        _THREAD_LOCAL.client = client
    return client


def classify_speaker_id(raw_spk: object, source_name: str) -> tuple[str, str]:
    if pd.isna(raw_spk):
        return "unavailable", "unavailable"
    val = str(raw_spk).strip()
    if val in ("", "-", "nan", "None", "unknown"):
        return "unavailable", "unavailable"
    if GENUINE_SPEAKER_RE.match(val):
        return val, "genuine_human"
    if PRESET_SPEAKER_RE.match(val):
        return val, "synthetic_preset"
    if source_name in ("CommonVoice", "EdgeTTS"):
        return "unavailable", "unavailable"
    return val, "other_unclassified"


def extract_utterance_stem(rel_path: str) -> str:
    stem = Path(rel_path).stem
    if "@" in stem:
        stem = stem.split("@")[-1]
    return stem


def evaluate_and_normalize(wav_path: Path) -> tuple[bool, list[str], dict, np.ndarray | None, int]:
    """Read WAV read-only, check Step 1 QC criteria, and compute active-RMS normalized waveform (-23 dBFS, -1 dBFS cap)."""
    reasons: list[str] = []
    try:
        info = sf.info(wav_path)
        data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
    except Exception as exc:
        return False, [f"corrupt_read_error:{type(exc).__name__}"], {"original_duration": 0.0, "original_sample_rate": 0}, None, 0

    n = len(mono)
    if sr <= 0 or n == 0 or np.isnan(mono).any() or np.isinf(mono).any():
        return False, ["corrupt_or_nan"], {"original_duration": 0.0, "original_sample_rate": int(sr)}, None, int(sr)

    raw_dur = float(n / sr)
    clip_frac = float(np.mean(np.abs(mono) >= 0.999))
    if clip_frac > MAX_CLIP_FRAC:
        reasons.append("severely_clipped_gt_0.5pct")

    hop = max(1, int(sr * 0.01))
    n_frm = n // hop
    if n_frm == 0:
        reasons.append("near_silent_no_frames")
        reasons.append("post_trim_short_lt_1.0s")
        return False, reasons, {
            "original_duration": round(raw_dur, 4),
            "post_trim_duration_50dB": 0.0,
            "original_sample_rate": int(sr),
            "raw_active_rms_db": -120.0,
            "clipped_frac": round(clip_frac, 6),
        }, None, int(sr)

    frm = mono[: n_frm * hop].reshape(n_frm, hop)
    frm_rms = np.sqrt(np.mean(frm ** 2, axis=1))
    active_idx = np.where(frm_rms >= SILENCE_THRESH_AMP)[0]
    if len(active_idx) == 0:
        reasons.append("near_silent_lt_-50dBFS")
        reasons.append("post_trim_short_lt_1.0s")
        return False, reasons, {
            "original_duration": round(raw_dur, 4),
            "post_trim_duration_50dB": 0.0,
            "original_sample_rate": int(sr),
            "raw_active_rms_db": -120.0,
            "clipped_frac": round(clip_frac, 6),
        }, None, int(sr)

    s0, s1 = int(active_idx[0]), int(active_idx[-1]) + 1
    post_trim_dur = min(raw_dur, (s1 - s0) * 0.01 + 0.10)  # +50 ms pad each side
    if post_trim_dur < MIN_POST_TRIM_SEC:
        reasons.append("post_trim_short_lt_1.0s")

    active_samples = mono[s0 * hop : min(n, s1 * hop)]
    act_rms = float(np.sqrt(np.mean(active_samples ** 2))) if len(active_samples) else 0.0
    act_rms_db = float(20.0 * np.log10(max(act_rms, 1e-12)))
    if act_rms_db < SILENCE_THRESH_DB:
        reasons.append("near_silent_lt_-50dBFS")

    if reasons:
        return False, reasons, {
            "original_duration": round(raw_dur, 4),
            "post_trim_duration_50dB": round(post_trim_dur, 4),
            "original_sample_rate": int(sr),
            "raw_active_rms_db": round(act_rms_db, 2),
            "clipped_frac": round(clip_frac, 6),
        }, None, int(sr)

    # Active-speech RMS normalization to -23.0 dBFS with -1.0 dBFS true-peak ceiling
    target_rms_amp = 10.0 ** (TARGET_RMS_DB / 20.0)
    desired_gain = target_rms_amp / max(act_rms, 1e-12)
    peak_raw = float(np.max(np.abs(mono)))
    max_safe_gain = PEAK_CEILING_AMP / max(peak_raw, 1e-12)
    applied_gain = min(desired_gain, max_safe_gain)
    norm_mono = np.clip(mono * applied_gain, -PEAK_CEILING_AMP, PEAK_CEILING_AMP).astype(np.float32)

    norm_active = norm_mono[s0 * hop : min(n, s1 * hop)]
    proc_act_rms = float(np.sqrt(np.mean(norm_active ** 2))) if len(norm_active) else 0.0
    proc_act_db = float(20.0 * np.log10(max(proc_act_rms, 1e-12)))
    proc_peak = float(np.max(np.abs(norm_mono)))

    metrics = {
        "original_duration": round(raw_dur, 4),
        "post_trim_duration_50dB": round(post_trim_dur, 4),
        "original_sample_rate": int(info.samplerate),
        "raw_active_rms_db": round(act_rms_db, 2),
        "processed_active_rms_db": round(proc_act_db, 2),
        "processed_peak_amp": round(proc_peak, 5),
        "peak_limited": bool(desired_gain > max_safe_gain),
        "clipped_frac": round(clip_frac, 6),
    }
    return True, [], metrics, norm_mono, int(sr)


def write_processed_wav(dest: Path, mono: np.ndarray, sr: int) -> None:
    if dest.exists() and dest.stat().st_size > 44:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".wav.part")
    sf.write(tmp, mono, sr, format="WAV", subtype="PCM_16")
    tmp.replace(dest)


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
        if data[pos : pos + 4] != b"PK\x01\x02":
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
                extra = data[ex_start : ex_start + ex_len]
                comp_sz, uncomp_sz, local_off, disk_num = parse_zip64_extra(
                    extra, comp_sz, uncomp_sz, local_off, disk_num
                )
            found[fn] = (disk_num, local_off, comp_sz, uncomp_sz, method)
            if len(found) == len(needed_names):
                break
    return found


def fetch_zip_member(parts: list[str], entry: tuple[int, int, int, int, int], max_retries: int = 4) -> bytes:
    disk_num, local_off, comp_sz, _, method = entry
    part_url = f"{BASE_URL}/{parts[disk_num]}"
    fetch_len = 30 + 256 + comp_sz + 128
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            client = get_thread_client()
            resp = client.get(part_url, headers={"Range": f"bytes={local_off}-{local_off + fetch_len - 1}"})
            if resp.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {resp.status_code}")
            buf = resp.content
            if buf[:4] != b"PK\x03\x04":
                raise RuntimeError("Invalid local ZIP header")
            l_fn_len, l_ex_len = struct.unpack_from("<HH", buf, 26)
            data_start = 30 + l_fn_len + l_ex_len
            comp_data = buf[data_start : data_start + comp_sz]
            if len(comp_data) < comp_sz and disk_num + 1 < len(parts):
                rem = comp_sz - len(comp_data)
                next_url = f"{BASE_URL}/{parts[disk_num + 1]}"
                r2 = client.get(next_url, headers={"Range": f"bytes=0-{rem - 1}"})
                comp_data += r2.content[:rem]
            if method == 0:
                return comp_data
            if method == 8:
                return zlib.decompress(comp_data, -15)
            raise RuntimeError(f"Unsupported compression {method}")
        except Exception as exc:
            last_exc = exc
            try:
                _THREAD_LOCAL.client.close()
            except Exception:
                pass
            _THREAD_LOCAL.client = None
            time.sleep(min(8.0, 0.75 * (2 ** attempt)))
    raise RuntimeError(f"Failed after retries: {last_exc}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_step1_qc", cfg["paths"]["logs_dir"])

    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"]) / "speechfake_step1_qc"
    refill_raw_dir = raw_dir / "speechfake_40k_refill"
    meta_dir = raw_dir / "speechfake_metadata" / "extracted" / "metadata"
    cd_cache = raw_dir / "speechfake_metadata" / "cd_cache"
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    refill_raw_dir.mkdir(parents=True, exist_ok=True)

    raw_manifest = pd.read_csv(manifests_dir / "speechfake_manifest.csv", keep_default_na=False)
    selected_ids_df = pd.read_csv(manifests_dir / "speechfake_selected_ids.csv", keep_default_na=False)
    used_rel_files = set(selected_ids_df["file"].tolist())

    logger.info(f"Step 1 QC starting on {len(raw_manifest):,} raw SpeechFake clips -> processed output: {proc_dir}")

    kept_rows = []
    dropped_rows = []
    stream_deficits: dict[str, int] = defaultdict(int)
    stream_meta: dict[str, dict] = {}
    before_stream_counts: dict[str, int] = defaultdict(int)

    for row in tqdm(raw_manifest.to_dict(orient="records"), desc="Step 1 QC + Norm"):
        stream_key = row["source_csv"]
        before_stream_counts[stream_key] += 1
        stream_meta[stream_key] = {
            "archive": row["corpus"] if row["label"] == "real" else "BD",
            "corpus": row["corpus"],
            "source_csv": row["source_csv"],
            "label": row["label"],
        }

        raw_path = Path(row["path"])
        passed, reasons, metrics, norm_mono, sr = evaluate_and_normalize(raw_path)

        if passed and norm_mono is not None:
            out_wav = proc_dir / row["csv_rel_path"]
            write_processed_wav(out_wav, norm_mono, sr)
            kept_rows.append({
                "path": str(out_wav),
                "raw_path": str(raw_path),
                "csv_rel_path": row["csv_rel_path"],
                "dataset": "speechfake",
                "source_dataset": "inclusionAI/SPEECHFAKE",
                "corpus": row["corpus"],
                "source_csv": row["source_csv"],
                "original_label": row["original_label"],
                "label": row["label"],
                "generator": row["generator"],
                "generator_type": row["generator_type"],
                "speaker_id": row["speaker_id"],
                "speaker_id_type": row["speaker_id_type"],
                "utterance_stem": row["utterance_stem"],
                "original_duration": metrics["original_duration"],
                "post_trim_duration_50dB": metrics["post_trim_duration_50dB"],
                "original_sample_rate": metrics["original_sample_rate"],
                "raw_active_rms_db": metrics["raw_active_rms_db"],
                "processed_active_rms_db": metrics["processed_active_rms_db"],
                "processed_peak_amp": metrics["processed_peak_amp"],
                "peak_limited": metrics["peak_limited"],
                "is_refill": False,
                "processing_history": "step1_qc_pass|active_rms_-23dBFS_peak_-1dBFS",
                "split": "",
            })
        else:
            stream_deficits[stream_key] += 1
            dropped_rows.append({
                "raw_path": str(raw_path),
                "csv_rel_path": row["csv_rel_path"],
                "corpus": row["corpus"],
                "source_csv": row["source_csv"],
                "original_label": row["original_label"],
                "label": row["label"],
                "generator": row["generator"],
                "generator_type": row["generator_type"],
                "speaker_id": row["speaker_id"],
                "utterance_stem": row["utterance_stem"],
                "original_duration": metrics.get("original_duration", 0.0),
                "post_trim_duration_50dB": metrics.get("post_trim_duration_50dB", 0.0),
                "raw_active_rms_db": metrics.get("raw_active_rms_db", -120.0),
                "clipped_frac": metrics.get("clipped_frac", 0.0),
                "drop_reasons": "|".join(reasons),
            })

    total_deficit = sum(stream_deficits.values())
    logger.info(
        f"Initial 40k QC pass={len(kept_rows):,}, dropped={total_deficit:,} "
        f"across {len(stream_deficits)} streams. Starting same-stream refill..."
    )

    # Same-stream refill from unused eligible SpeechFake English pool
    refill_added_by_stream: dict[str, int] = defaultdict(int)
    refill_tested_rejected = 0

    # Prepare candidate pools per stream with deficit
    candidate_batches: list[dict] = []
    for s_idx, (stream_csv, deficit) in enumerate(sorted(stream_deficits.items())):
        if deficit <= 0:
            continue
        csv_path = meta_dir / stream_csv
        full_df = pd.read_csv(csv_path)
        en = full_df[full_df["language"].astype(str).str.strip().str.lower() == "en"].copy()
        en = en[~en["file"].isin(used_rel_files)].sort_values("file").reset_index(drop=True)
        # Shuffle deterministically and pick buffer (2x deficit + 10)
        en_shuf = en.sample(frac=1.0, random_state=seed + 500 + s_idx).reset_index(drop=True)
        n_fetch = min(len(en_shuf), int(math.ceil(deficit * 1.6)) + 20)
        meta_info = stream_meta[stream_csv]
        for row in en_shuf.head(n_fetch).to_dict(orient="records"):
            row["archive"] = meta_info["archive"]
            row["corpus"] = meta_info["corpus"]
            row["source_csv"] = stream_csv
            candidate_batches.append(row)

    # Index refill candidates against cached ZIP Central Directories
    entry_map: dict[tuple[str, str], tuple[int, int, int, int, int]] = {}
    cand_df = pd.DataFrame(candidate_batches)
    if len(cand_df) > 0:
        for archive_name, grp in cand_df.groupby("archive"):
            spec = ARCHIVES[archive_name]
            cd_path = cd_cache / f"{archive_name}.cd.bin"
            prefix = spec["strip_prefix"]
            zip_names = {(f[len(prefix):] if prefix and f.startswith(prefix) else f) for f in grp["file"].tolist()}
            found = index_needed_entries(cd_path, zip_names)
            for zname, meta_t in found.items():
                entry_map[(archive_name, zname)] = meta_t

        # Download candidate WAVs into raw/speechfake_40k_refill (resumable)
        def fetch_cand(row: dict) -> dict | None:
            archive_name = row["archive"]
            spec = ARCHIVES[archive_name]
            prefix = spec["strip_prefix"]
            rel_csv = row["file"]
            zname = rel_csv[len(prefix):] if prefix and rel_csv.startswith(prefix) else rel_csv
            entry = entry_map.get((archive_name, zname))
            if entry is None:
                return None
            dest = refill_raw_dir / rel_csv
            if not (dest.exists() and dest.stat().st_size > 44):
                dest.parent.mkdir(parents=True, exist_ok=True)
                wav_bytes = fetch_zip_member(spec["parts"], entry)
                info = sf.info(io.BytesIO(wav_bytes))
                if info.frames <= 0:
                    return None
                tmp = dest.with_suffix(".wav.part")
                tmp.write_bytes(wav_bytes)
                tmp.replace(dest)
            row["raw_path"] = str(dest)
            return row

        fetched_cands = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(fetch_cand, r) for r in candidate_batches]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Fetch refill pool"):
                try:
                    res = fut.result()
                    if res is not None:
                        fetched_cands.append(res)
                except Exception as exc:
                    logger.warning(f"Refill fetch error: {exc}")

        # Preserve deterministic order by original candidate list
        fetched_by_file = {r["file"]: r for r in fetched_cands}
        for row in candidate_batches:
            stream_csv = row["source_csv"]
            if refill_added_by_stream[stream_csv] >= stream_deficits[stream_csv]:
                continue
            cand = fetched_by_file.get(row["file"])
            if cand is None:
                continue
            raw_path = Path(cand["raw_path"])
            passed, reasons, metrics, norm_mono, sr = evaluate_and_normalize(raw_path)
            if not passed or norm_mono is None:
                refill_tested_rejected += 1
                continue

            out_wav = proc_dir / cand["file"]
            write_processed_wav(out_wav, norm_mono, sr)
            orig_label = str(cand["label"]).strip().lower()
            norm_label = LABEL_MAP.get(orig_label, orig_label)
            spk_id, spk_type = classify_speaker_id(cand["speaker"], cand["corpus"])
            model_name = str(cand["model"]).strip()
            gen_type = str(cand["generator"]).strip()

            kept_rows.append({
                "path": str(out_wav),
                "raw_path": str(raw_path),
                "csv_rel_path": cand["file"],
                "dataset": "speechfake",
                "source_dataset": "inclusionAI/SPEECHFAKE",
                "corpus": cand["corpus"],
                "source_csv": stream_csv,
                "original_label": orig_label,
                "label": norm_label,
                "generator": "none" if model_name in ("", "-") else model_name,
                "generator_type": "none" if gen_type in ("", "-") else gen_type,
                "speaker_id": spk_id,
                "speaker_id_type": spk_type,
                "utterance_stem": extract_utterance_stem(cand["file"]),
                "original_duration": metrics["original_duration"],
                "post_trim_duration_50dB": metrics["post_trim_duration_50dB"],
                "original_sample_rate": metrics["original_sample_rate"],
                "raw_active_rms_db": metrics["raw_active_rms_db"],
                "processed_active_rms_db": metrics["processed_active_rms_db"],
                "processed_peak_amp": metrics["processed_peak_amp"],
                "peak_limited": metrics["peak_limited"],
                "is_refill": True,
                "processing_history": "step1_refill_qc_pass|active_rms_-23dBFS_peak_-1dBFS",
                "split": "",
            })
            refill_added_by_stream[stream_csv] += 1

    # Save manifests & reports
    clean_df = pd.DataFrame(kept_rows)
    dropped_df = pd.DataFrame(dropped_rows)

    clean_manifest_path = manifests_dir / "speechfake_step1_manifest.csv"
    dropped_path = manifests_dir / "speechfake_step1_dropped.csv"
    clean_df.to_csv(clean_manifest_path, index=False)
    dropped_df.to_csv(dropped_path, index=False)

    # Recompute 218 speaker overlap flag on the cleaned manifest
    overlap_df = pd.read_csv(manifests_dir / "speechfake_speaker_overlap.csv")
    overlap_spks = set(overlap_df["speaker_id"].astype(str))
    clean_df["speaker_overlap_real_fake"] = clean_df["speaker_id"].isin(overlap_spks)
    clean_df.to_csv(clean_manifest_path, index=False)

    # Build before/after table by stream
    clean_df["stream"] = clean_df.apply(lambda r: r["corpus"] if r["label"] == "real" else f"{r['generator_type']}|{r['generator']}", axis=1)
    raw_manifest["stream"] = raw_manifest.apply(lambda r: r["corpus"] if r["label"] == "real" else f"{r['generator_type']}|{r['generator']}", axis=1)
    dropped_df["stream"] = dropped_df.apply(lambda r: r["corpus"] if r["label"] == "real" else f"{r['generator_type']}|{r['generator']}", axis=1)

    stream_stats = []
    for st in sorted(raw_manifest["stream"].unique()):
        b_cnt = int((raw_manifest["stream"] == st).sum())
        d_cnt = int((dropped_df["stream"] == st).sum()) if len(dropped_df) else 0
        a_cnt = int((clean_df["stream"] == st).sum())
        ref_cnt = int(((clean_df["stream"] == st) & (clean_df["is_refill"])).sum())
        stream_stats.append({
            "stream": st,
            "before": b_cnt,
            "dropped": d_cnt,
            "drop_rate_pct": round(100.0 * d_cnt / max(b_cnt, 1), 2),
            "refilled": ref_cnt,
            "after": a_cnt,
        })

    report = {
        "step": "Step 1 - Quality Control",
        "thresholds": {
            "min_post_trim_duration_sec": MIN_POST_TRIM_SEC,
            "silence_threshold_dBFS": SILENCE_THRESH_DB,
            "edge_pad_ms_each_side": 50,
            "max_clipped_fraction": MAX_CLIP_FRAC,
            "target_active_rms_dBFS": TARGET_RMS_DB,
            "true_peak_ceiling_dBFS": PEAK_CEILING_DB,
        },
        "before_counts": {
            "total": int(len(raw_manifest)),
            "by_label": raw_manifest["label"].value_counts().to_dict(),
        },
        "dropped_counts": {
            "total": int(len(dropped_df)),
            "by_label": dropped_df["label"].value_counts().to_dict() if len(dropped_df) else {},
            "by_reason": dropped_df["drop_reasons"].value_counts().to_dict() if len(dropped_df) else {},
        },
        "refill_counts": {
            "total_refilled": int(clean_df["is_refill"].sum()),
            "refill_candidates_rejected_by_qc": int(refill_tested_rejected),
            "by_label": clean_df[clean_df["is_refill"]]["label"].value_counts().to_dict(),
        },
        "after_counts": {
            "total": int(len(clean_df)),
            "by_label": clean_df["label"].value_counts().to_dict(),
            "peak_limited_clips": int(clean_df["peak_limited"].sum()),
            "processed_active_rms_median_dBFS": round(float(clean_df["processed_active_rms_db"].median()), 2),
        },
        "by_stream": stream_stats,
        "outputs": {
            "processed_dir": str(proc_dir),
            "refill_raw_dir": str(refill_raw_dir),
            "step1_manifest_csv": str(clean_manifest_path),
            "dropped_csv": str(dropped_path),
        },
    }
    report_path = manifests_dir / "speechfake_step1_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        f"Step 1 complete: before={len(raw_manifest):,}, dropped={len(dropped_df):,}, "
        f"refilled={int(clean_df['is_refill'].sum()):,}, after={len(clean_df):,} "
        f"(real={(clean_df['label']=='real').sum():,}, fake={(clean_df['label']=='fake').sum():,})"
    )
    logger.info(f"Report -> {report_path} | Log -> {log_path}")


if __name__ == "__main__":
    main()
