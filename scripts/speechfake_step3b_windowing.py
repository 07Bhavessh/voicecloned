"""SpeechFake Step 3B: Split-Aware Fixed 2.0s Window Extraction, Normalization, and Duration-Bin Balancing."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

SAMPLE_RATE = 16000
WINDOW_SECONDS = 2.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)  # 32,000
MAX_WINDOWS_PER_CLIP = 2
HOP_SAMPLES = 160  # 10 ms at 16 kHz
EDGE_PAD_SAMPLES = 800  # 50 ms at 16 kHz
SILENCE_THRESH_DB = -50.0
SILENCE_THRESH_AMP = 10.0 ** (SILENCE_THRESH_DB / 20.0)
TARGET_RMS_DB = -23.0
TARGET_RMS_AMP = 10.0 ** (TARGET_RMS_DB / 20.0)
PEAK_CEILING_DB = -1.0
PEAK_CEILING_AMP = 10.0 ** (PEAK_CEILING_DB / 20.0)

DUR_BINS = [2.0, 3.0, 4.0, 6.0, 10.0, 1e9]
DUR_LABELS = ["2-3s", "3-4s", "4-6s", "6-10s", "10s+"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpeechFake Step 3B: Split-aware 2.0s physical windowing.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--workers", type=int, default=8, help="Worker threads for WAV window extraction")
    return parser.parse_args()


def assign_dur_bin(dur: float) -> str:
    for hi, lbl in zip(DUR_BINS[1:], DUR_LABELS):
        if dur < hi:
            return lbl
    return DUR_LABELS[-1]


def process_one_clip(task: tuple[int, dict, Path]) -> tuple[list[dict], list[dict]]:
    """Read Step 1/2 normalized WAV read-only, apply symmetric -50 dBFS trim + 50 ms pad, cut up to 2 x 2.0s windows."""
    idx, row, windows_root = task
    src_path = Path(row["path"])
    split = str(row["split"])

    data, sr = sf.read(src_path, dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"Expected 16000 Hz in {src_path}, got {sr}")
    mono = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1)
    n = len(mono)

    # Symmetric -50 dBFS active-speech detection over 10 ms frames + 50 ms padding each side
    n_frm = n // HOP_SAMPLES
    if n_frm == 0:
        return [], [{
            "source_clip_id": row["source_clip_id"],
            "split": split,
            "split_group_id": row["split_group_id"],
            "label": row["label"],
            "corpus": row["corpus"],
            "generator_type": row["generator_type"],
            "generator": row["generator"],
            "actual_trimmed_duration": 0.0,
            "post_trim_duration_50dB": row["post_trim_duration_50dB"],
            "exclusion_reason": "post_trim_no_frames_lt_2.0s",
        }]

    frm = mono[: n_frm * HOP_SAMPLES].reshape(n_frm, HOP_SAMPLES)
    frm_rms = np.sqrt(np.mean(frm ** 2, axis=1))
    active_idx = np.where(frm_rms >= SILENCE_THRESH_AMP)[0]
    if len(active_idx) == 0:
        return [], [{
            "source_clip_id": row["source_clip_id"],
            "split": split,
            "split_group_id": row["split_group_id"],
            "label": row["label"],
            "corpus": row["corpus"],
            "generator_type": row["generator_type"],
            "generator": row["generator"],
            "actual_trimmed_duration": 0.0,
            "post_trim_duration_50dB": row["post_trim_duration_50dB"],
            "exclusion_reason": "post_trim_near_silent_lt_2.0s",
        }]

    s0, s1 = int(active_idx[0]), int(active_idx[-1]) + 1
    trim_start = max(0, s0 * HOP_SAMPLES - EDGE_PAD_SAMPLES)
    trim_end = min(n, s1 * HOP_SAMPLES + EDGE_PAD_SAMPLES)
    trimmed = mono[trim_start:trim_end]
    trimmed_dur = float(len(trimmed) / SAMPLE_RATE)

    if len(trimmed) < WINDOW_SAMPLES:
        return [], [{
            "source_clip_id": row["source_clip_id"],
            "split": split,
            "split_group_id": row["split_group_id"],
            "label": row["label"],
            "corpus": row["corpus"],
            "generator_type": row["generator_type"],
            "generator": row["generator"],
            "actual_trimmed_duration": round(trimmed_dur, 4),
            "post_trim_duration_50dB": row["post_trim_duration_50dB"],
            "exclusion_reason": "post_trim_short_lt_2.0s",
        }]

    n_possible = min(MAX_WINDOWS_PER_CLIP, len(trimmed) // WINDOW_SAMPLES)
    dur_bin = assign_dur_bin(trimmed_dur)
    kept_windows: list[dict] = []
    excluded: list[dict] = []

    out_split_dir = windows_root / split
    for w_i in range(n_possible):
        start = w_i * WINDOW_SAMPLES
        seg = trimmed[start : start + WINDOW_SAMPLES]
        w_frm = seg.reshape(WINDOW_SAMPLES // HOP_SAMPLES, HOP_SAMPLES)
        w_frm_rms = np.sqrt(np.mean(w_frm ** 2, axis=1))
        w_act_mask = w_frm_rms >= SILENCE_THRESH_AMP
        if not np.any(w_act_mask):
            excluded.append({
                "source_clip_id": row["source_clip_id"],
                "split": split,
                "split_group_id": row["split_group_id"],
                "label": row["label"],
                "corpus": row["corpus"],
                "generator_type": row["generator_type"],
                "generator": row["generator"],
                "actual_trimmed_duration": round(trimmed_dur, 4),
                "post_trim_duration_50dB": row["post_trim_duration_50dB"],
                "exclusion_reason": f"window_{w_i}_near_silent_lt_-50dBFS",
            })
            continue

        act_samples = w_frm[w_act_mask].reshape(-1)
        act_rms = float(np.sqrt(np.mean(act_samples ** 2)))
        act_rms_db = float(20.0 * np.log10(max(act_rms, 1e-12)))
        if act_rms_db < SILENCE_THRESH_DB:
            excluded.append({
                "source_clip_id": row["source_clip_id"],
                "split": split,
                "split_group_id": row["split_group_id"],
                "label": row["label"],
                "corpus": row["corpus"],
                "generator_type": row["generator_type"],
                "generator": row["generator"],
                "actual_trimmed_duration": round(trimmed_dur, 4),
                "post_trim_duration_50dB": row["post_trim_duration_50dB"],
                "exclusion_reason": f"window_{w_i}_active_rms_lt_-50dBFS",
            })
            continue

        desired_gain = TARGET_RMS_AMP / max(act_rms, 1e-12)
        peak_raw = float(np.max(np.abs(seg)))
        max_safe_gain = PEAK_CEILING_AMP / max(peak_raw, 1e-12)
        peak_limited = desired_gain > max_safe_gain
        applied_gain = min(desired_gain, max_safe_gain)
        norm_seg = np.clip(seg * applied_gain, -PEAK_CEILING_AMP, PEAK_CEILING_AMP)

        pcm16 = np.round(norm_seg * 32767.0).astype(np.int16)
        pcm16_f = pcm16.astype(np.float32) / 32768.0
        w_pcm_sha = hashlib.sha256(pcm16.tobytes()).hexdigest()

        # Re-measure quantized PCM-16 window metrics
        q_frm = pcm16_f.reshape(WINDOW_SAMPLES // HOP_SAMPLES, HOP_SAMPLES)
        q_frm_rms = np.sqrt(np.mean(q_frm ** 2, axis=1))
        q_act_mask = q_frm_rms >= SILENCE_THRESH_AMP
        q_act_rms = float(np.sqrt(np.mean(q_frm[q_act_mask] ** 2))) if np.any(q_act_mask) else 0.0
        q_act_db = float(20.0 * np.log10(max(q_act_rms, 1e-12)))
        q_peak = float(np.max(np.abs(pcm16_f)))
        q_sil_frac = float(np.mean(~q_act_mask))

        win_id = f"SF_W_{split}_{idx:05d}_w{w_i}"
        out_path = out_split_dir / f"{idx:05d}_w{w_i}.wav"
        sf.write(out_path, pcm16, SAMPLE_RATE, subtype="PCM_16")

        rec = dict(row)
        rec["source_processed_path"] = rec.pop("path")
        rec["window_id"] = win_id
        rec["window_path"] = str(out_path)
        rec["window_index"] = w_i
        rec["window_duration_sec"] = WINDOW_SECONDS
        rec["actual_trimmed_duration"] = round(trimmed_dur, 4)
        rec["duration_bin"] = dur_bin
        rec["window_active_rms_db"] = round(q_act_db, 3)
        rec["window_peak_amp"] = round(q_peak, 5)
        rec["window_peak_limited"] = bool(peak_limited)
        rec["window_silence_frac"] = round(q_sil_frac, 4)
        rec["window_pcm_sha256"] = w_pcm_sha
        kept_windows.append(rec)

    if len(kept_windows) == 0 and len(excluded) == 0:
        excluded.append({
            "source_clip_id": row["source_clip_id"],
            "split": split,
            "split_group_id": row["split_group_id"],
            "label": row["label"],
            "corpus": row["corpus"],
            "generator_type": row["generator_type"],
            "generator": row["generator"],
            "actual_trimmed_duration": round(trimmed_dur, 4),
            "post_trim_duration_50dB": row["post_trim_duration_50dB"],
            "exclusion_reason": "all_windows_excluded",
        })
    else:
        for r in kept_windows:
            r["windows_from_source"] = len(kept_windows)

    return kept_windows, excluded


def stratified_subsample(sub_df: pd.DataFrame, target_n: int, strata_col: str, rng: np.random.Generator) -> list[int]:
    """Deterministically sample target_n row positions proportionally across strata without starved streams."""
    if target_n >= len(sub_df):
        return sub_df.index.tolist()
    if target_n <= 0:
        return []

    counts = sub_df[strata_col].value_counts().sort_index()
    exact_quotas = counts * (target_n / len(sub_df))
    alloc = np.floor(exact_quotas).astype(int)
    rem = target_n - int(alloc.sum())
    if rem > 0:
        fracs = (exact_quotas - alloc).sort_values(ascending=False, kind="mergesort")
        for k in fracs.index[:rem]:
            if alloc[k] < counts[k]:
                alloc[k] += 1

    picked: list[int] = []
    for k, k_n in alloc.items():
        if k_n <= 0:
            continue
        pool = sub_df.index[sub_df[strata_col] == k].to_numpy()
        chosen = rng.choice(pool, size=int(k_n), replace=False)
        picked.extend(chosen.tolist())
    return sorted(picked)


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_step3b_windowing", cfg["paths"]["logs_dir"])

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"])
    windows_root = proc_dir / "speechfake_step3_windows"
    (windows_root / "train").mkdir(parents=True, exist_ok=True)
    (windows_root / "val").mkdir(parents=True, exist_ok=True)

    s3a_path = manifests_dir / "speechfake_step3a_split_manifest.csv"
    df_src = pd.read_csv(s3a_path, keep_default_na=False)
    logger.info(f"Loaded {len(df_src):,} Step 3A split rows from {s3a_path}")

    tasks = [(idx, row, windows_root) for idx, row in enumerate(df_src.to_dict(orient="records"))]
    all_windows: list[dict] = []
    all_excluded: list[dict] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for kept_w, excl_w in tqdm(pool.map(process_one_clip, tasks, chunksize=64), total=len(tasks), desc="Step 3B 2.0s Windowing"):
            all_windows.extend(kept_w)
            all_excluded.extend(excl_w)

    win_df = pd.DataFrame(all_windows)
    excl_df = pd.DataFrame(all_excluded)
    logger.info(f"Extracted {len(win_df):,} valid 2.0s windows; excluded {len(excl_df):,} short/silent entries")

    # Independent within-split duration-bin balancing (seed=42)
    win_df["strata_key"] = np.where(
        win_df["label"] == "real",
        "REAL|" + win_df["corpus"],
        win_df["generator_type"] + "|" + win_df["generator"],
    )
    rng = np.random.default_rng(seed)
    balanced_indices: list[int] = []
    bin_balance_summary = {}

    for sp in ("train", "val"):
        sp_sub = win_df[win_df["split"] == sp]
        sp_bins = {}
        for d_bin in DUR_LABELS:
            r_sub = sp_sub[(sp_sub["duration_bin"] == d_bin) & (sp_sub["label"] == "real")]
            f_sub = sp_sub[(sp_sub["duration_bin"] == d_bin) & (sp_sub["label"] == "fake")]
            target_each = min(len(r_sub), len(f_sub))
            r_pick = stratified_subsample(r_sub, target_each, "strata_key", rng)
            f_pick = stratified_subsample(f_sub, target_each, "strata_key", rng)
            balanced_indices.extend(r_pick)
            balanced_indices.extend(f_pick)
            sp_bins[d_bin] = {
                "real_unbalanced_windows": int(len(r_sub)),
                "fake_unbalanced_windows": int(len(f_sub)),
                "balanced_each_class": int(target_each),
                "balanced_total_bin": int(2 * target_each),
            }
        bin_balance_summary[sp] = sp_bins

    balanced_set = set(balanced_indices)
    win_df["selected_in_balanced"] = win_df.index.isin(balanced_set)
    win_df = win_df.drop(columns=["strata_key"])

    # Verify zero cross-split leakage on extracted windows
    tr_w = win_df[win_df["split"] == "train"]
    va_w = win_df[win_df["split"] == "val"]
    ignore = {"", "unavailable", "none", "singleton", "1", "tmp_cn"}
    for col in ("split_group_id", "source_clip_id", "true_canonical_utterance_id", "real_nv_speaker_id", "vc_source_speaker_id"):
        ov = (set(tr_w[col]) - ignore) & (set(va_w[col]) - ignore)
        if ov:
            raise RuntimeError(f"Window cross-split leakage in {col}: {len(ov)}")

    bal_df = win_df[win_df["selected_in_balanced"]].copy().reset_index(drop=True)
    val_unbal_df = va_w.copy().reset_index(drop=True)
    val_bal_df = bal_df[bal_df["split"] == "val"].copy().reset_index(drop=True)

    p_all = manifests_dir / "speechfake_step3b_all_windows_manifest.csv"
    p_bal = manifests_dir / "speechfake_step3b_balanced_manifest.csv"
    p_val_u = manifests_dir / "speechfake_step3b_val_unbalanced_manifest.csv"
    p_val_b = manifests_dir / "speechfake_step3b_val_balanced_manifest.csv"
    p_excl = manifests_dir / "speechfake_step3b_excluded_short.csv"

    win_df.to_csv(p_all, index=False)
    bal_df.to_csv(p_bal, index=False)
    val_unbal_df.to_csv(p_val_u, index=False)
    val_bal_df.to_csv(p_val_b, index=False)
    excl_df.to_csv(p_excl, index=False)

    # Disk usage check on windows_root
    disk_files = 0
    disk_bytes = 0
    for f in windows_root.rglob("*.wav"):
        disk_files += 1
        disk_bytes += f.stat().st_size

    # Source-clip selection rate by label, split, and stream
    win_src_ids_all = set(win_df["source_clip_id"])
    win_src_ids_bal = set(bal_df["source_clip_id"])
    df_src["stream_tag"] = np.where(
        df_src["label"] == "real",
        "REAL|" + df_src["corpus"],
        df_src["generator_type"] + "|" + df_src["generator"],
    )
    win_df["stream_tag"] = np.where(
        win_df["label"] == "real",
        "REAL|" + win_df["corpus"],
        win_df["generator_type"] + "|" + win_df["generator"],
    )
    bal_df["stream_tag"] = np.where(
        bal_df["label"] == "real",
        "REAL|" + bal_df["corpus"],
        bal_df["generator_type"] + "|" + bal_df["generator"],
    )

    stream_selection = []
    for st, grp in df_src.groupby("stream_tag"):
        src_n = len(grp)
        surv_clips = int(grp["source_clip_id"].isin(win_src_ids_all).sum())
        bal_clips = int(grp["source_clip_id"].isin(win_src_ids_bal).sum())
        unbal_w = win_df[win_df["stream_tag"] == st]
        bal_w = bal_df[bal_df["stream_tag"] == st]
        stream_selection.append({
            "stream": st,
            "source_clips": src_n,
            "surviving_source_clips_ge_2s": surv_clips,
            "clip_survival_rate_pct": round(100.0 * surv_clips / src_n, 2),
            "unbalanced_windows_total": int(len(unbal_w)),
            "unbalanced_train_windows": int((unbal_w["split"] == "train").sum()),
            "unbalanced_val_windows": int((unbal_w["split"] == "val").sum()),
            "balanced_source_clips_used": bal_clips,
            "balanced_windows_total": int(len(bal_w)),
            "balanced_train_windows": int((bal_w["split"] == "train").sum()),
            "balanced_val_windows": int((bal_w["split"] == "val").sum()),
        })

    # Trimmed duration percentiles for surviving vs excluded
    trimmed_s = win_df.drop_duplicates("source_clip_id")["actual_trimmed_duration"].astype(float)
    excl_short = excl_df[excl_df["exclusion_reason"].str.contains("short|no_frames|near_silent")]

    report = {
        "step": "SpeechFake Step 3B — Split-Aware Physical Windowing",
        "status": "complete_waiting_for_step4_approval",
        "seed": seed,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "parameters": {
            "sample_rate": SAMPLE_RATE,
            "window_seconds": WINDOW_SECONDS,
            "window_samples": WINDOW_SAMPLES,
            "non_overlapping": True,
            "max_windows_per_clip": MAX_WINDOWS_PER_CLIP,
            "zero_padding": False,
            "silence_threshold_dBFS": SILENCE_THRESH_DB,
            "symmetric_edge_pad_ms": 50,
            "target_active_rms_dBFS": TARGET_RMS_DB,
            "peak_ceiling_dBFS": PEAK_CEILING_DB,
            "subtype": "PCM_16",
        },
        "summary_counts": {
            "source_clips_input": int(len(df_src)),
            "source_clips_yielding_windows": int(len(win_src_ids_all)),
            "source_clips_excluded_total": int(len(df_src) - len(win_src_ids_all)),
            "excluded_by_reason": excl_df["exclusion_reason"].value_counts().to_dict() if len(excl_df) else {},
            "excluded_by_label": excl_df["label"].value_counts().to_dict() if len(excl_df) else {},
            "all_valid_windows": {
                "total": int(len(win_df)),
                "train_real": int(((tr_w["label"] == "real")).sum()),
                "train_fake": int(((tr_w["label"] == "fake")).sum()),
                "val_real": int(((va_w["label"] == "real")).sum()),
                "val_fake": int(((va_w["label"] == "fake")).sum()),
            },
            "balanced_windows": {
                "total": int(len(bal_df)),
                "train_real": int(((bal_df["split"] == "train") & (bal_df["label"] == "real")).sum()),
                "train_fake": int(((bal_df["split"] == "train") & (bal_df["label"] == "fake")).sum()),
                "val_real": int(((bal_df["split"] == "val") & (bal_df["label"] == "real")).sum()),
                "val_fake": int(((bal_df["split"] == "val") & (bal_df["label"] == "fake")).sum()),
            },
        },
        "duration_and_normalization_stats": {
            "surviving_clips_trimmed_duration_percentiles": {
                k: round(float(v), 4)
                for k, v in zip(
                    ["min", "p5", "p25", "p50", "p75", "p95", "max"],
                    np.percentile(trimmed_s, [0, 5, 25, 50, 75, 95, 100]),
                )
            },
            "window_active_rms_db": {
                "mean": round(float(win_df["window_active_rms_db"].mean()), 4),
                "median": round(float(win_df["window_active_rms_db"].median()), 4),
                "min": round(float(win_df["window_active_rms_db"].min()), 4),
                "max": round(float(win_df["window_active_rms_db"].max()), 4),
            },
            "window_peak_limited_count": int(win_df["window_peak_limited"].sum()),
            "window_peak_amp_max": round(float(win_df["window_peak_amp"].max()), 5),
        },
        "independent_bin_balancing": bin_balance_summary,
        "stream_selection_rates": stream_selection,
        "disk_usage": {
            "windows_dir": str(windows_root),
            "wav_files_written": disk_files,
            "total_bytes": disk_bytes,
            "total_mb": round(disk_bytes / (1024 * 1024), 2),
            "total_gb": round(disk_bytes / (1024 ** 3), 3),
        },
        "outputs": {
            "all_windows_manifest_csv": str(p_all),
            "balanced_manifest_csv": str(p_bal),
            "val_unbalanced_manifest_csv": str(p_val_u),
            "val_balanced_manifest_csv": str(p_val_b),
            "excluded_short_csv": str(p_excl),
            "log_path": str(log_path),
        },
    }

    rep_path = manifests_dir / "speechfake_step3b_windowing_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        f"Step 3B complete in {report['runtime_seconds']}s | all_windows={len(win_df):,}, "
        f"balanced={len(bal_df):,} (train={len(bal_df[bal_df['split']=='train']):,}, val={len(val_bal_df):,}), "
        f"val_unbalanced={len(val_unbal_df):,}, disk={report['disk_usage']['total_gb']} GB"
    )


if __name__ == "__main__":
    main()
