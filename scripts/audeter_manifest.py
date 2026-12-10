"""Stage 3: Build the AUDETER sample manifest and quality/language audit report without downloading or dropping rows."""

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

CORPUS_LANGUAGE_EVIDENCE = {
    "audiobook": "paper arXiv:2509.04345 Table 11: parler-tts/mls_eng (English MLS); waveform not verified",
    "celebrity": "paper arXiv:2509.04345 Sec 3.2.1 & Table 11: In-the-Wild English subset; waveform not verified",
    "crowdsource": "paper arXiv:2509.04345 Table 2 & 11: Common Voice 13.0 (16,372 val + 16,372 test = en); waveform not verified",
    "us_congress": "paper arXiv:2509.04345 Table 11: MLCommons/peoples_speech clean (English); waveform not verified",
}

LICENSE_NAME = "CC BY-NC-ND 4.0"
LICENSE_NOTE = (
    "NonCommercial (no commercial use) and NoDerivatives (no redistribution of modified/resampled/segmented derivatives)."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage 3 AUDETER manifest and audit report.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    return parser.parse_args()


def inspect_wav_quality(wav_path: Path, min_clip_sec: float) -> dict:
    """Measure duration, sample rate, channels, subtype, and signal flags without modifying or dropping the file."""
    flags: list[str] = []
    try:
        info = sf.info(wav_path)
        data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        dur = float(len(mono) / sr) if sr > 0 else 0.0
        peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
        rms = float(np.sqrt(np.mean(mono ** 2))) if len(mono) else 0.0
        rms_db = float(20.0 * np.log10(max(rms, 1e-12)))
        clipped_frac = float(np.mean(np.abs(mono) >= 0.999)) if len(mono) else 0.0
        has_nan = bool(np.isnan(mono).any() or np.isinf(mono).any())

        if has_nan or sr <= 0 or len(mono) == 0:
            flags.append("corrupt_or_empty")
        if peak == 0.0:
            flags.append("exact_zero_silence")
        elif rms_db < -50.0:
            flags.append("near_silent_lt_-50dBFS")
        elif rms_db < -40.0:
            flags.append("quiet_lt_-40dBFS")
        if clipped_frac > 0.01:
            flags.append("clipped_gt_1pct")
        if dur < min_clip_sec:
            flags.append(f"short_lt_{min_clip_sec}s")
        elif dur > 20.0:
            flags.append("long_gt_20s")

        return {
            "original_duration": round(dur, 4),
            "original_sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "subtype": str(info.subtype),
            "rms_db": round(rms_db, 2),
            "peak_amp": round(peak, 5),
            "quality_flag": "|".join(flags) if flags else "ok",
        }
    except Exception as exc:
        return {
            "original_duration": 0.0,
            "original_sample_rate": 0,
            "channels": 0,
            "subtype": "ERROR",
            "rms_db": -120.0,
            "peak_amp": 0.0,
            "quality_flag": f"corrupt_read_error:{type(exc).__name__}",
        }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    logger, log_path = setup_logger("audeter_manifest", cfg["paths"]["logs_dir"])

    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    sample_root = raw_dir / "audeter_sample"
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    manifests_dir.mkdir(parents=True, exist_ok=True)
    min_clip_sec = float(cfg["audio"]["min_clip_seconds"])

    wav_files = sorted(sample_root.rglob("*.wav"))
    logger.info(f"Scanning {len(wav_files)} AUDETER WAV files under {sample_root}")

    rows = []
    for wav_path in tqdm(wav_files, desc="AUDETER manifest"):
        rel = wav_path.relative_to(sample_root)
        # Expected layout: <corpus>/<category>/<generator>/<split_folder>/<filename>.wav
        parts = rel.parts
        if len(parts) < 5:
            logger.warning(f"Unexpected relative path layout: {rel}")
            continue
        corpus, category, generator, source_split = parts[0], parts[1], parts[2], parts[3]
        q = inspect_wav_quality(wav_path, min_clip_sec)
        rows.append({
            "path": str(wav_path),
            "dataset": "audeter",
            "source_dataset": "wqz995/AUDETER",
            "corpus": corpus,
            "source_split_folder": source_split,
            "label": "fake",
            "generator": generator,
            "generator_type": category,
            "speaker_id": "unavailable",
            "speaker_id_type": "unavailable",
            "speaker_overlap_real_fake": False,
            "original_duration": q["original_duration"],
            "original_sample_rate": q["original_sample_rate"],
            "channels": q["channels"],
            "subtype": q["subtype"],
            "rms_db": q["rms_db"],
            "peak_amp": q["peak_amp"],
            "language": "en_corpus_unverified",
            "waveform_lang_verified": False,
            "language_evidence": CORPUS_LANGUAGE_EVIDENCE.get(corpus, "unknown corpus; waveform not verified"),
            "quality_flag": q["quality_flag"],
            "split": "",
        })

    df = pd.DataFrame(rows)
    manifest_path = manifests_dir / "audeter_manifest.csv"
    df.to_csv(manifest_path, index=False)

    questionable = df[df["quality_flag"] != "ok"]
    q_path = manifests_dir / "audeter_questionable_records.csv"
    questionable.to_csv(q_path, index=False)

    audit = {
        "dataset": "audeter",
        "source_dataset": "wqz995/AUDETER",
        "license": LICENSE_NAME,
        "license_restrictions": LICENSE_NOTE,
        "target_full_clips": int(cfg["targets"]["datasets"]["audeter"]["target_clips"]),
        "sample_total_rows": int(len(df)),
        "label_counts": df["label"].value_counts().to_dict(),
        "corpus_counts": df["corpus"].value_counts().to_dict(),
        "generator_type_counts": df["generator_type"].value_counts().to_dict(),
        "generator_counts": df["generator"].value_counts().sort_index().to_dict(),
        "speaker_id_counts": df["speaker_id"].value_counts().to_dict(),
        "sample_rate_counts": {str(k): int(v) for k, v in df["original_sample_rate"].value_counts().items()},
        "subtype_counts": df["subtype"].value_counts().to_dict(),
        "waveform_language_verified": False,
        "language_audit_note": (
            "All 4 source corpora are English-based per arXiv:2509.04345 Sec 3.2.1 & Table 11, "
            "but .tar shards contain no language metadata and individual waveform language verification "
            "has NOT been performed."
        ),
        "questionable_counts_by_flag": questionable["quality_flag"].value_counts().to_dict(),
        "questionable_total_rows": int(len(questionable)),
        "rows_dropped": 0,
        "manifest_path": str(manifest_path),
        "questionable_csv_path": str(q_path),
    }

    report_path = manifests_dir / "audeter_audit_report.json"
    report_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    logger.info(f"Wrote AUDETER manifest ({len(df)} rows, 0 dropped) -> {manifest_path}")
    logger.info(f"Questionable rows flagged ({len(questionable)}) -> {q_path}")
    logger.info(f"Audit report -> {report_path}")
    logger.info(f"Label counts: {audit['label_counts']} | Generators: {len(audit['generator_counts'])}")
    logger.info(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
