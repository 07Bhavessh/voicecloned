"""Stage 3: Build the SpeechFake manifest (40k or sample), full catalog overlap audit, and quality flags."""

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
    parser = argparse.ArgumentParser(description="Build SpeechFake manifest and speaker-overlap audit.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--source-dir",
        type=str,
        default="speechfake_40k",
        help="Subdirectory under raw_data_dir (default: speechfake_40k)",
    )
    return parser.parse_args()


def classify_speaker_id(raw_spk: object, source_name: str) -> tuple[str, str]:
    """Preserve genuine human speaker IDs, separate synthetic TTS presets, and mark missing as unavailable."""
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


def inspect_wav_quality(wav_path: Path, min_clip_sec: float) -> dict:
    """Measure signal properties without modifying or deleting any audio files."""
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

    for p in sorted((meta_dir / "Real").glob("*.csv")):
        df = pd.read_csv(p)
        en = df[df["language"].astype(str).str.strip().str.lower() == "en"].copy()
        if len(en) == 0:
            excluded_notes.append({"csv": f"Real/{p.name}", "reason": "0 language=='en' rows", "total_rows": len(df)})
            continue
        en["corpus"] = p.stem
        en["source_csv"] = f"Real/{p.name}"
        frames.append(en)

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
        frames.append(en)

    edge_path = meta_dir / "MD" / "TTS_EdgeTTS_en.csv"
    if edge_path.exists():
        edge_df = pd.read_csv(edge_path)
        edge_en = edge_df[edge_df["language"].astype(str).str.strip().str.lower() == "en"].copy()
        edge_en["corpus"] = "MD"
        edge_en["source_csv"] = "MD/TTS_EdgeTTS_en.csv"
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
    """Identify every speaker appearing in both REAL and FAKE records across full catalog and selected manifest."""
    known = catalog[catalog["speaker_id"] != "unavailable"].copy()
    grouped = (
        known.groupby(["speaker_id", "speaker_id_type", "norm_label"])
        .agg(clip_count=("file", "size"))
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

    meta_agg = (
        known.groupby("speaker_id")
        .agg(
            corpora=("corpus", lambda s: ",".join(sorted(set(s)))),
            models=("model", lambda s: ",".join(sorted(set(str(x) for x in s if str(x) != "-")))),
        )
        .reset_index()
    )
    overlap_full = piv.merge(meta_agg, on="speaker_id", how="left")

    cur_real_spks = set(sample_df.loc[(sample_df["label"] == "real") & (sample_df["speaker_id"] != "unavailable"), "speaker_id"])
    cur_fake_spks = set(sample_df.loc[(sample_df["label"] == "fake") & (sample_df["speaker_id"] != "unavailable"), "speaker_id"])
    cur_overlap = cur_real_spks & cur_fake_spks

    overlap_full["in_current_manifest_real"] = overlap_full["speaker_id"].isin(cur_real_spks)
    overlap_full["in_current_manifest_fake"] = overlap_full["speaker_id"].isin(cur_fake_spks)
    overlap_full["in_current_manifest_both"] = overlap_full["speaker_id"].isin(cur_overlap)

    overlap_only = overlap_full[overlap_full["appears_in_both_real_and_fake"]].sort_values("speaker_id").reset_index(drop=True)
    both_spks_set = set(overlap_only["speaker_id"])

    summary = {
        "full_catalog_unique_known_speakers": int(len(overlap_full)),
        "full_catalog_by_speaker_id_type": overlap_full["speaker_id_type"].value_counts().to_dict(),
        "full_catalog_overlapping_real_and_fake_speakers": int(len(both_spks_set)),
        "current_manifest_unique_real_speakers": int(len(cur_real_spks)),
        "current_manifest_unique_fake_speakers": int(len(cur_fake_spks)),
        "current_manifest_overlapping_real_and_fake_speakers": int(len(cur_overlap)),
    }
    return overlap_only, both_spks_set, summary


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    logger, log_path = setup_logger("speechfake_manifest", cfg["paths"]["logs_dir"])

    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    meta_dir = raw_dir / "speechfake_metadata" / "extracted" / "metadata"
    audio_root = raw_dir / args.source_dir
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    manifests_dir.mkdir(parents=True, exist_ok=True)
    min_clip_sec = float(cfg["audio"]["min_clip_seconds"])

    catalog, pool_summary = load_full_english_catalog(meta_dir, logger)
    catalog_lookup = catalog.drop_duplicates(subset=["file"]).set_index("file").to_dict(orient="index")

    wav_files = sorted(audio_root.rglob("*.wav"))
    logger.info(f"Scanning {len(wav_files):,} SpeechFake WAV files under {audio_root}")

    rows = []
    unmatched_files = []
    non_english_files = []

    for wav_path in tqdm(wav_files, desc="SpeechFake manifest"):
        rel_posix = wav_path.relative_to(audio_root).as_posix()
        meta = catalog_lookup.get(rel_posix)
        if meta is None:
            unmatched_files.append(rel_posix)
            logger.warning(f"File not found in English metadata catalog: {rel_posix}")
            continue

        orig_label = str(meta["label"]).strip().lower()
        norm_label = LABEL_MAP.get(orig_label, orig_label)
        lang = str(meta.get("language", "")).strip().lower()
        if lang != "en":
            non_english_files.append((rel_posix, lang))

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
            "original_label": orig_label,
            "label": norm_label,
            "generator": generator,
            "generator_type": generator_type,
            "speaker_id": spk_id,
            "speaker_id_type": spk_type,
            "utterance_stem": extract_utterance_stem(rel_posix),
            "speaker_overlap_real_fake": False,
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

    sf_cfg = cfg["targets"]["datasets"]["speechfake"]
    audit = {
        "dataset": "speechfake",
        "source_dataset": "inclusionAI/SPEECHFAKE",
        "source_dir": str(audio_root),
        "license": "CC BY 4.0",
        "target_full_clips": {
            "total": int(sf_cfg["target_clips"]),
            "real": int(sf_cfg["real_target_clips"]),
            "fake": int(sf_cfg["fake_target_clips"]),
        },
        "manifest_total_rows": int(len(df)),
        "label_counts": df["label"].value_counts().to_dict(),
        "corpus_counts": df["corpus"].value_counts().to_dict(),
        "generator_type_counts": df["generator_type"].value_counts().to_dict(),
        "generator_stream_counts": df.groupby(["generator_type", "generator"]).size().to_dict() if len(df) else {},
        "speaker_id_type_counts": df["speaker_id_type"].value_counts().to_dict(),
        "rows_with_overlapping_speaker": int(df["speaker_overlap_real_fake"].sum()),
        "sample_rate_counts": {str(k): int(v) for k, v in df["original_sample_rate"].value_counts().items()},
        "language_counts": df["language"].value_counts().to_dict(),
        "unmatched_files": unmatched_files,
        "non_english_files": non_english_files,
        "questionable_counts_by_flag": questionable["quality_flag"].value_counts().to_dict(),
        "questionable_total_rows": int(len(questionable)),
        "rows_dropped": 0,
        "speaker_overlap_summary": overlap_summary,
    }
    # Convert tuple keys from groupby to string for JSON
    audit["generator_stream_counts"] = {f"{k[0]}|{k[1]}": int(v) for k, v in audit["generator_stream_counts"].items()}

    report_path = manifests_dir / "speechfake_audit_report.json"
    report_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    logger.info(f"Wrote SpeechFake manifest ({len(df):,} rows, 0 dropped) -> {manifest_path}")
    logger.info(f"Questionable rows flagged ({len(questionable):,}) -> {q_path}")
    logger.info(f"Audit report -> {report_path}")
    logger.info(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
