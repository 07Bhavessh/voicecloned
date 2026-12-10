"""Stage 3: SpeechFake shortcut investigation comparing real vs fake across format, loudness, duration, silence, and spectrum."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 3 SpeechFake shortcut check.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--max-waveform-files", type=int, default=4000, help="Stratified cap for spectral/silence analysis")
    return parser.parse_args()


def measure_clip_shortcuts(wav_path: Path) -> dict:
    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    n = len(mono)
    dc = float(abs(np.mean(mono))) if n else 0.0

    hop = max(1, int(sr * 0.01))  # 10 ms frame
    n_frames = n // hop
    if n_frames > 0:
        trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
        frm_rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
    else:
        frm_rms = np.array([0.0], dtype=np.float32)

    thresh = 10 ** (-50.0 / 20.0)
    active = np.where(frm_rms >= thresh)[0]
    if len(active) == 0:
        lead_ms = n / sr * 1000.0 if sr else 0.0
        trail_ms = lead_ms
        sil_frac = 1.0
    else:
        lead_ms = float(active[0] * hop / sr * 1000.0)
        trail_ms = float(max(0, n - (active[-1] + 1) * hop) / sr * 1000.0)
        sil_frac = float(np.mean(frm_rms < thresh))

    # Spectral energy ratios in 16 kHz band (4-8 kHz and 7-8 kHz)
    seg = mono[: min(n, sr * 4)] if sr > 0 else mono
    if len(seg) > 0:
        fft = np.abs(np.fft.rfft(seg)) ** 2
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        tot_e = float(np.sum(fft)) + 1e-12
        e_4_8k = float(np.sum(fft[freqs >= 4000.0]) / tot_e)
        e_7_8k = float(np.sum(fft[freqs >= 7000.0]) / tot_e)
    else:
        e_4_8k, e_7_8k = 0.0, 0.0

    return {
        "dc_offset": dc,
        "lead_sil_ms": lead_ms,
        "trail_sil_ms": trail_ms,
        "silence_frac": sil_frac,
        "e_4_8k": e_4_8k,
        "e_7_8k": e_7_8k,
    }


def summarize_group(df: pd.DataFrame, cols: list[str]) -> dict:
    out = {
        "count": int(len(df)),
        "sample_rates": {str(k): int(v) for k, v in df["original_sample_rate"].value_counts().items()},
        "subtypes": df["subtype"].value_counts().to_dict(),
    }
    for col in cols:
        if col in df.columns:
            out[col] = {
                "mean": round(float(df[col].mean()), 4),
                "median": round(float(df[col].median()), 4),
                "p95": round(float(df[col].quantile(0.95)), 4),
            }
    return out


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_shortcut_check", cfg["paths"]["logs_dir"])

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    manifest_path = manifests_dir / "speechfake_manifest.csv"
    df = pd.read_csv(manifest_path, keep_default_na=False)
    logger.info(f"Loaded {len(df):,} rows from {manifest_path}")

    # Full-manifest metadata stats (duration, sample rate, subtype, rms_db)
    base_cols = ["original_duration", "rms_db", "peak_amp"]
    full_summary = {
        "by_label": {lbl: summarize_group(grp, base_cols) for lbl, grp in df.groupby("label")},
        "by_corpus": {c: summarize_group(grp, base_cols) for c, grp in df.groupby("corpus")},
        "by_generator_type": {g: summarize_group(grp, base_cols) for g, grp in df.groupby("generator_type")},
    }

    # Stratified sample across (label, corpus, generator_type) for silence & spectral shortcut metrics
    if len(df) > args.max_waveform_files:
        frac = args.max_waveform_files / len(df)
        parts = [
            grp.sample(n=min(len(grp), max(1, int(round(len(grp) * frac)))), random_state=seed)
            for _, grp in df.groupby(["label", "corpus", "generator_type"], sort=True)
        ]
        sub_df = pd.concat(parts, ignore_index=True)
    else:
        sub_df = df.copy()

    logger.info(f"Measuring waveform silence & bandwidth shortcuts on {len(sub_df):,} stratified clips...")
    wf_metrics = pd.DataFrame([measure_clip_shortcuts(Path(p)) for p in tqdm(sub_df["path"], desc="Shortcut scan")])
    merged = pd.concat([sub_df.reset_index(drop=True), wf_metrics], axis=1)

    wf_cols = ["original_duration", "rms_db", "lead_sil_ms", "trail_sil_ms", "silence_frac", "e_4_8k", "e_7_8k", "dc_offset"]
    waveform_summary = {
        "scanned_clips": int(len(merged)),
        "by_label": {lbl: summarize_group(grp, wf_cols) for lbl, grp in merged.groupby("label")},
        "by_corpus": {c: summarize_group(grp, wf_cols) for c, grp in merged.groupby("corpus")},
        "by_generator_type": {g: summarize_group(grp, wf_cols) for g, grp in merged.groupby("generator_type")},
    }

    findings = []
    r_stats = waveform_summary["by_label"].get("real", {})
    f_stats = waveform_summary["by_label"].get("fake", {})
    if r_stats and f_stats:
        if abs(r_stats["trail_sil_ms"]["median"] - f_stats["trail_sil_ms"]["median"]) > 80:
            findings.append(
                f"Trailing silence differs strongly: REAL median={r_stats['trail_sil_ms']['median']:.1f} ms "
                f"vs FAKE median={f_stats['trail_sil_ms']['median']:.1f} ms (driven by CommonVoice)."
            )
        if abs(r_stats["original_duration"]["median"] - f_stats["original_duration"]["median"]) > 0.8:
            findings.append(
                f"Duration differs: REAL median={r_stats['original_duration']['median']:.2f} s "
                f"vs FAKE median={f_stats['original_duration']['median']:.2f} s."
            )
        if abs(r_stats["e_7_8k"]["mean"] - f_stats["e_7_8k"]["mean"]) > 0.002:
            findings.append(
                f"High-frequency (7-8 kHz) energy differs: REAL mean={r_stats['e_7_8k']['mean']:.4f} "
                f"vs FAKE mean={f_stats['e_7_8k']['mean']:.4f} (likely MP3 pre-compression in CommonVoice)."
            )

    report = {
        "dataset": "speechfake",
        "manifest_rows": int(len(df)),
        "full_manifest_summary": full_summary,
        "waveform_shortcut_summary": waveform_summary,
        "shortcut_findings": findings,
    }

    out_path = manifests_dir / "speechfake_shortcut_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"Wrote shortcut report -> {out_path}")
    for f in findings:
        logger.info(f"FINDING: {f}")
    logger.info(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
