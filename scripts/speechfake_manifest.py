"""Stage 3: Build the SpeechFake sample manifest, full English pool audit, and speaker-overlap report."""

from __future__ import annotations

import argparse
import json
import re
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

LABEL_MAP = {"bonafide": "real", "spoof": "fake"}
GENUINE_SPEAKER_RE = re.compile(r"^(LT|VC)\d+$")
PRESET_SPEAKER_RE = re.compile(r"^TTS\d+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage 3 SpeechFake manifest and audit reports.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    return parser.parse_args()


def classify_speaker_id(raw_spk: object, source_name: str) -> tuple[str, str]:
    """Preserve real speaker IDs, distinguish synthetic presets, and mark missing as unavailable."""
    if pd.isna(raw_spk):
        return "unavailable", "unavailable"
    val = str(raw_spk).strip()
    if val in ("", "-", "nan", "None", "unknown"):
        return "unavailable", "unavailable"
    if GENUINE_SPEAKER_RE.match(val):
        return val, "genuine_human"
    if PRESET_SPEAKER_RE.match(val):
        return val, "synthetic_preset"
    # Fallback for any other non-empty ID
    if source_name in ("CommonVoice", "EdgeTTS"):
        return "unavailable", "unavailable"
    return val, "other_unclassified"


def inspect_wav_quality(wav_path: Path, min_clip_sec: float) -> dict:
    """Measure audio signal stats without modifying or deleting files."""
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


def load_full_english_catalog(meta_dir: Path, logger) -> tuple[pd.DataFrame, dict]:
    """Load full English metadata catalog from Real/, BD/ (filtered language=='en'), and MD/TTS_EdgeTTS_en.csv."""
    frames = []
    excluded_notes = []

    # 1. Real/ English CSVs
    for p in sorted((meta_dir / "Real").glob("*.csv")):
        df = pd.read_csv(p)
        en = df[df["language"].astype(str).str.strip().str.lower() == "en"].copy()
        if len(en) == 0:
            excluded_notes.append({"csv": f"Real/{p.name}", "reason": "0 language=='en' rows", "total_rows": len(df)})
            continue
        en["corpus"] = p.stem
        en["source_csv"] = f"Real/{p.name}"
        en["audio_downloaded_in_sample"] = False
        frames.append(en)

    # 2. BD/ English CSVs (explicitly using BD/TTS_MeloTTS.csv filtered by language=='en')
    for p in sorted((meta_dir / "BD").glob("*.csv")):
        df = pd.read_csv(p)
        en = df[df["language"].astype(str).str.strip().str.lower() == "en"].copy()
        if len(en) == 0:
            excluded_notes.append({
                "csv": f"BD/{p.name}",
                "reason": f"0 language=='en' rows (languages={df['language'].value_counts().to_dict()})",
                "total_rows": len(df),
            })
            continue
        en["corpus"] = "BD"
        en["source_csv"] = f"BD/{p.name}"
        en["audio_downloaded_in_sample"] = False
        frames.append(en)

    # 3. MD/EdgeTTS only (exclude MD/TTS_MeloTTS_en.csv and duplicate BD pointers)
    edge_path = meta_dir / "MD" / "TTS_EdgeTTS_en.csv"
    if edge_path.exists():
        edge_df = pd.read_csv(edge_path)
        edge_en = edge_df[edge_df["language"].astype(str).str.strip().str.lower() == "en"].copy()
        edge_en["corpus"] = "MD"
        edge_en["source_csv"] = "MD/TTS_EdgeTTS_en.csv"
        edge_en["audio_downloaded_in_sample"] = False
        frames.append(edge_en)

    for p in sorted((meta_dir / "MD").glob("*en*.csv")):
        if p.name == "TTS_EdgeTTS_en.csv":
            continue
        reason = (
            "Excluded: mislabels 34,825 zh clips as en (use BD/TTS_MeloTTS.csv filtered by language=='en')"
            if p.name == "TTS_MeloTTS_en.csv"
            else "Excluded: duplicate pointer to BD/ files already included from BD/*.csv"
        )
        excluded_notes.append({"csv": f"MD/{p.name}", "reason": reason})

    catalog = pd.concat(frames, ignore_index=True)
    catalog["norm_label"] = catalog["label"].map(LABEL_MAP)
    spk_parsed = [classify_speaker_id(s, c) for s, c in zip(catalog["speaker"], catalog["corpus"])]
    catalog["speaker_id"] = [x[0] for x in spk_parsed]
    catalog["speaker_id_type"] = [x[1] for x in spk_parsed]

    logger.info(
        f"Full English candidate catalog: {len(catalog):,} rows "
        f"(real={(catalog['norm_label'] == 'real').sum():,}, "
        f"fake={(catalog['norm_label'] == 'fake').sum():,})"
    )
    pool_summary = {
        "real_by_corpus": catalog[catalog["norm_label"] == "real"]["corpus"].value_counts().to_dict(),
        "fake_bd_models_count": int(catalog[catalog["corpus"] == "BD"]["model"].nunique()),
        "fake_bd_by_model": catalog[catalog["corpus"] == "BD"]["model"].value_counts().sort_index().to_dict(),
        "fake_md_edgetts_count": int((catalog["source_csv"] == "MD/TTS_EdgeTTS_en.csv").sum()),
        "excluded_csvs": excluded_notes,
    }
    return catalog, pool_summary


def build_speaker_overlap_report(catalog: pd.DataFrame, sample_df: pd.DataFrame) -> tuple[pd.DataFrame, set[str], dict]:
    """Identify every speaker appearing in both REAL and FAKE records across the full catalog and sample."""
    known = catalog[catalog["speaker_id"] != "unavailable"].copy()
    grouped = (
        known.groupby(["speaker_id", "speaker_id_type", "norm_label"])
        .agg(
            clip_count=("file", "size"),
            corpora=("corpus", lambda s: ",".join(sorted(set(s)))),
            models=("model", lambda s: ",".join(sorted(set(str(x) for x in s)))),
        )
        .reset_index()
    )

    piv = grouped.pivot(index=["speaker_id", "speaker_id_type"], columns="norm_label", values="clip_count").fillna(0)
    for col in ("real", "fake"):
        if col not in piv.columns:
            piv[col] = 0
    piv = piv.reset_index()
    piv["real"] = piv["real"].astype(int)
    piv["fake"] = piv["fake"].astype(int)
    piv["appears_in_both_real_and_fake"] = (piv["real"] > 0) & (piv["fake"] > 0)

    # Add models & corpora metadata
    meta_agg = (
        known.groupby("speaker_id")
        .agg(
            corpora=("corpus", lambda s: ",".join(sorted(set(s)))),
            models=("model", lambda s: ",".join(sorted(set(str(x) for x in s if str(x) != "-")))),
        )
        .reset_index()
    )
    overlap_full = piv.merge(meta_agg, on="speaker_id", how="left")

    sample_real_spks = set(sample_df.loc[(sample_df["label"] == "real") & (sample_df["speaker_id"] != "unavailable"), "speaker_id"])
    sample_fake_spks = set(sample_df.loc[(sample_df["label"] == "fake") & (sample_df["speaker_id"] != "unavailable"), "speaker_id"])
    sample_overlap = sample_real_spks & sample_fake_spks

    overlap_full["in_current_sample_real"] = overlap_full["speaker_id"].isin(sample_real_spks)
    overlap_full["in_current_sample_fake"] = overlap_full["speaker_id"].isin(sample_fake_spks)
    overlap_full["in_current_sample_both"] = overlap_full["speaker_id"].isin(sample_overlap)

    overlap_only = overlap_full[overlap_full["appears_in_both_real_and_fake"]].sort_values("speaker_id").reset_index(drop=True)
    both_spks_set = set(overlap_only["speaker_id"])

    summary = {
        "full_catalog_unique_known_speakers": int(len(overlap_full)),
        "full_catalog_by_speaker_id_type": overlap_full["speaker_id_type"].value_counts().to_dict(),
        "full_catalog_real_only_speakers": int(((overlap_full["real"] > 0) & (overlap_full["fake"] == 0)).sum()),
        "full_catalog_fake_only_speakers": int(((overlap_full["fake"] > 0) & (overlap_full["real"] == 0)).sum()),
        "full_catalog_overlapping_real_and_fake_speakers": int(len(both_spks_set)),
        "full_catalog_overlapping_real_clips": int(overlap_only["real"].sum()),
        "full_catalog_overlapping_fake_clips": int(overlap_only["fake"].sum()),
        "sample_unique_real_speakers": int(len(sample_real_spks)),
        "sample_unique_fake_speakers": int(len(sample_fake_spks)),
        "sample_overlapping_real_and_fake_speakers": int(len(sample_overlap)),
        "sample_overlapping_speaker_ids": sorted(sample_overlap),
        "limitations": {
            "CommonVoice": "50,000 English real clips have NO speaker IDs (all '-' -> marked 'unavailable'); speaker separation cannot be guaranteed for CommonVoice in Stage 6.",
            "EdgeTTS": "20,000 MD/EdgeTTS English fake clips have NO speaker IDs (all '-' -> marked 'unavailable').",
            "TTS_presets": "Single-voice TTS preset IDs (e.g., TTS018 shared across 7 TTS models) are tagged 'synthetic_preset', distinct from genuine human speaker IDs ('LT*', 'VC*').",
        },
    }
    return overlap_only, both_spks_set, summary


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    logger, log_path = setup_logger("speechfake_manifest", cfg["paths"]["logs_dir"])

    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    meta_dir = raw_dir / "speechfake_metadata" / "extracted" / "metadata"
    sample_root = raw_dir / "speechfake_sample"
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    manifests_dir.mkdir(parents=True, exist_ok=True)
    min_clip_sec = float(cfg["audio"]["min_clip_seconds"])

    # 1. Audit full English candidate catalog (metadata only, no new audio downloaded)
    catalog, pool_summary = load_full_english_catalog(meta_dir, logger)
    catalog_lookup = catalog.drop_duplicates(subset=["file"]).set_index("file").to_dict(orient="index")

    # 2. Scan all existing downloaded WAV files in speechfake_sample
    wav_files = sorted(sample_root.rglob("*.wav"))
    logger.info(f"Scanning {len(wav_files)} SpeechFake sample WAV files under {sample_root}")

    rows = []
    unmatched_files = []
    non_english_files = []

    for wav_path in tqdm(wav_files, desc="SpeechFake manifest"):
        rel_posix = wav_path.relative_to(sample_root).as_posix()
        meta = catalog_lookup.get(rel_posix)
        if meta is None:
            unmatched_files.append(rel_posix)
            logger.warning(f"File not found in English metadata catalog: {rel_posix}")
            continue

        lang = str(meta.get("language", "")).strip().lower()
        if lang != "en":
            non_english_files.append((rel_posix, lang))

        norm_label = LABEL_MAP.get(str(meta["label"]).strip().lower(), str(meta["label"]))
        corpus = str(meta["corpus"])
        spk_id, spk_type = classify_speaker_id(meta["speaker"], corpus)
        model_name = str(meta["model"]).strip()
        gen_type = str(meta["generator"]).strip()
        generator = "none" if model_name in ("", "-") else model_name
        generator_type = "none" if gen_type in ("", "-") else gen_type

        q = inspect_wav_quality(wav_path, min_clip_sec)
        rows.append({
            "path": str(wav_path),
            "csv_rel_path": rel_posix,
            "dataset": "speechfake",
            "source_dataset": "inclusionAI/SPEECHFAKE",
            "corpus": corpus,
            "source_csv": str(meta["source_csv"]),
            "label": norm_label,
            "generator": generator,
            "generator_type": generator_type,
            "speaker_id": spk_id,
            "speaker_id_type": spk_type,
            "speaker_overlap_real_fake": False,  # populated after overlap cross-reference
            "original_duration": q["original_duration"],
            "original_sample_rate": q["original_sample_rate"],
            "channels": q["channels"],
            "subtype": q["subtype"],
            "rms_db": q["rms_db"],
            "peak_amp": q["peak_amp"],
            "language": lang,
            "waveform_lang_verified": False,
            "language_evidence": f"metadata_csv:{meta['source_csv']} language=={lang}",
            "quality_flag": q["quality_flag"],
            "split": "",
        })

    df = pd.DataFrame(rows)

    # 3. Cross-reference the 218 overlapping real/fake speakers across full English catalog + sample
    overlap_df, overlap_spks_set, overlap_summary = build_speaker_overlap_report(catalog, df)
    df["speaker_overlap_real_fake"] = df["speaker_id"].isin(overlap_spks_set)

    manifest_path = manifests_dir / "speechfake_manifest.csv"
    df.to_csv(manifest_path, index=False)

    overlap_csv_path = manifests_dir / "speechfake_speaker_overlap.csv"
    overlap_df.to_csv(overlap_csv_path, index=False)

    questionable = df[df["quality_flag"] != "ok"]
    q_path = manifests_dir / "speechfake_questionable_records.csv"
    questionable.to_csv(q_path, index=False)

    pool_path = manifests_dir / "speechfake_candidate_pool_audit.json"
    pool_path.write_text(json.dumps(pool_summary, indent=2), encoding="utf-8")

    audit = {
        "dataset": "speechfake",
        "source_dataset": "inclusionAI/SPEECHFAKE",
        "license": "CC BY 4.0",
        "target_full_clips": {
            "total": int(cfg["targets"]["datasets"]["speechfake"]["target_clips"]),
            "real": int(cfg["targets"]["datasets"]["speechfake"]["real_target_clips"]),
            "fake": int(cfg["targets"]["datasets"]["speechfake"]["fake_target_clips"]),
        },
        "sample_total_rows": int(len(df)),
        "label_counts": df["label"].value_counts().to_dict(),
        "corpus_counts": df["corpus"].value_counts().to_dict(),
        "generator_type_counts": df["generator_type"].value_counts().to_dict(),
        "generator_counts": df["generator"].value_counts().sort_index().to_dict(),
        "speaker_id_type_counts": df["speaker_id_type"].value_counts().to_dict(),
        "sample_rows_with_overlapping_speaker": int(df["speaker_overlap_real_fake"].sum()),
        "sample_rate_counts": {str(k): int(v) for k, v in df["original_sample_rate"].value_counts().items()},
        "language_counts": df["language"].value_counts().to_dict(),
        "unmatched_sample_files": unmatched_files,
        "non_english_sample_files": non_english_files,
        "questionable_counts_by_flag": questionable["quality_flag"].value_counts().to_dict(),
        "questionable_total_rows": int(len(questionable)),
        "rows_dropped": 0,
        "speaker_overlap_summary": overlap_summary,
        "candidate_pool_totals": {
            "real_en_available": int(sum(pool_summary["real_by_corpus"].values())),
            "fake_bd_en_available": int(sum(pool_summary["fake_bd_by_model"].values())),
            "fake_md_edgetts_en_available": int(pool_summary["fake_md_edgetts_count"]),
        },
        "outputs": {
            "manifest_csv": str(manifest_path),
            "speaker_overlap_csv": str(overlap_csv_path),
            "questionable_csv": str(q_path),
            "candidate_pool_json": str(pool_path),
        },
    }

    report_path = manifests_dir / "speechfake_audit_report.json"
    report_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    logger.info(f"Wrote SpeechFake manifest ({len(df)} rows, 0 dropped) -> {manifest_path}")
    logger.info(
        f"Speaker overlap report ({len(overlap_df)} overlapping speakers across full catalog; "
        f"{overlap_summary['sample_overlapping_real_and_fake_speakers']} overlapping in current sample) -> {overlap_csv_path}"
    )
    logger.info(f"Questionable rows flagged ({len(questionable)}) -> {q_path}")
    logger.info(f"Audit report -> {report_path}")
    logger.info(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
