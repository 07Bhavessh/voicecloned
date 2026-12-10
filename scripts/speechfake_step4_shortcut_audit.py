"""Overall Stage 3 — SpeechFake Step 4: Shortcut Re-measurement, Metadata-Only Classifiers, and Mitigation Analysis."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

SAMPLE_RATE = 16000
HOP_SAMPLES = 160  # 10 ms at 16 kHz
SILENCE_THRESH_DB = -50.0
SILENCE_THRESH_AMP = 10.0 ** (SILENCE_THRESH_DB / 20.0)

TIER1_ACOUSTIC_FEATURES = [
    "overall_rms_db",
    "window_active_rms_db",
    "window_peak_amp",
    "crest_factor_db",
    "window_peak_limited",
    "clip_frac",
    "window_silence_frac",
    "lead_sil_ms",
    "trail_sil_ms",
    "exact_zero_frac",
    "dc_offset",
    "zcr",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_rolloff_85_hz",
    "spectral_rolloff_95_hz",
    "spectral_flatness",
    "e_0_1k",
    "e_1_2k",
    "e_2_4k",
    "e_4_6k",
    "e_6_7k",
    "e_7_8k",
    "e_4_8k",
    "hf_steepness_db",
]

PIPELINE_METADATA_FEATURES = [
    "original_duration",
    "actual_trimmed_duration",
    "windows_from_source",
    "window_index",
    "original_sample_rate",
    "is_refill_int",
]

TIER2_FEATURES = TIER1_ACOUSTIC_FEATURES + PIPELINE_METADATA_FEATURES

NORM_ONLY_FEATURES = [
    "window_active_rms_db",
    "overall_rms_db",
    "window_peak_amp",
    "crest_factor_db",
    "window_peak_limited",
    "clip_frac",
]

HF_CUTOFF_FEATURES = {"e_6_7k", "e_7_8k", "e_4_8k", "hf_steepness_db", "spectral_rolloff_95_hz"}
SILENCE_NORM_FEATURES = set(NORM_ONLY_FEATURES) | {"window_silence_frac", "lead_sil_ms", "trail_sil_ms", "exact_zero_frac"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overall Stage 3 / Step 4 shortcut audit and metadata-only baselines.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--workers", type=int, default=8, help="Worker threads for WAV summary extraction")
    parser.add_argument("--reuse-features", action="store_true", help="Reuse existing speechfake_step4_shortcut_features.csv if present")
    return parser.parse_args()


def extract_window_summary(row: dict) -> dict:
    """Compute scalar acoustic, silence, normalization, and spectral-bandwidth summaries without altering audio."""
    wp = Path(row["window_path"])
    data, sr = sf.read(wp, dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE or data.shape[1] != 1:
        raise RuntimeError(f"Unexpected WAV format in {wp}: sr={sr}, shape={data.shape}")
    x = data[:, 0]
    n = len(x)

    dc_offset = float(abs(np.mean(x)))
    overall_rms = float(np.sqrt(np.mean(x ** 2)))
    overall_rms_db = float(20.0 * np.log10(max(overall_rms, 1e-12)))
    peak_amp = float(np.max(np.abs(x)))
    peak_db = float(20.0 * np.log10(max(peak_amp, 1e-12)))
    crest_factor_db = float(peak_db - overall_rms_db)
    clip_frac = float(np.mean(np.abs(x) >= 0.999))
    exact_zero_frac = float(np.mean(x == 0.0))
    zcr = float(np.mean((x[:-1] * x[1:]) < 0.0)) if n > 1 else 0.0

    # Frame silence structure (< -50 dBFS, 10 ms frames)
    n_frm = n // HOP_SAMPLES
    frm = x[: n_frm * HOP_SAMPLES].reshape(n_frm, HOP_SAMPLES)
    frm_rms = np.sqrt(np.mean(frm ** 2, axis=1))
    act_idx = np.where(frm_rms >= SILENCE_THRESH_AMP)[0]
    if len(act_idx) == 0:
        sil_frac = 1.0
        lead_ms = float(n / sr * 1000.0)
        trail_ms = lead_ms
    else:
        sil_frac = float(np.mean(frm_rms < SILENCE_THRESH_AMP))
        lead_ms = float(act_idx[0] * HOP_SAMPLES / sr * 1000.0)
        trail_ms = float(max(0, n - (act_idx[-1] + 1) * HOP_SAMPLES) / sr * 1000.0)

    # Global scalar spectral summary (NOT per-frame spectrogram / MFCC / LFCC)
    win = np.hanning(n).astype(np.float32)
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    tot_e = float(np.sum(spec)) + 1e-20
    p_norm = spec / tot_e

    centroid = float(np.sum(freqs * p_norm))
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * p_norm)))
    cum_e = np.cumsum(p_norm)
    rolloff_85 = float(freqs[min(len(freqs) - 1, int(np.searchsorted(cum_e, 0.85)))])
    rolloff_95 = float(freqs[min(len(freqs) - 1, int(np.searchsorted(cum_e, 0.95)))])

    pos_spec = spec[1:] + 1e-20  # exclude DC bin for flatness stability
    flatness = float(np.exp(np.mean(np.log(pos_spec))) / (np.mean(pos_spec) + 1e-20))

    e_0_1k = float(np.sum(p_norm[(freqs >= 0.0) & (freqs < 1000.0)]))
    e_1_2k = float(np.sum(p_norm[(freqs >= 1000.0) & (freqs < 2000.0)]))
    e_2_4k = float(np.sum(p_norm[(freqs >= 2000.0) & (freqs < 4000.0)]))
    e_4_6k = float(np.sum(p_norm[(freqs >= 4000.0) & (freqs < 6000.0)]))
    e_6_7k = float(np.sum(p_norm[(freqs >= 6000.0) & (freqs < 7000.0)]))
    e_7_8k = float(np.sum(p_norm[freqs >= 7000.0]))
    e_4_8k = float(e_4_6k + e_6_7k + e_7_8k)
    hf_steepness_db = float(10.0 * np.log10((e_4_6k + 1e-12) / (e_7_8k + 1e-12)))

    return {
        "window_id": row["window_id"],
        "overall_rms_db": round(overall_rms_db, 4),
        "window_peak_amp": round(peak_amp, 5),
        "crest_factor_db": round(crest_factor_db, 4),
        "clip_frac": round(clip_frac, 6),
        "window_silence_frac": round(sil_frac, 4),
        "lead_sil_ms": round(lead_ms, 2),
        "trail_sil_ms": round(trail_ms, 2),
        "exact_zero_frac": round(exact_zero_frac, 6),
        "dc_offset": round(dc_offset, 7),
        "zcr": round(zcr, 5),
        "spectral_centroid_hz": round(centroid, 2),
        "spectral_bandwidth_hz": round(bandwidth, 2),
        "spectral_rolloff_85_hz": round(rolloff_85, 2),
        "spectral_rolloff_95_hz": round(rolloff_95, 2),
        "spectral_flatness": round(flatness, 6),
        "e_0_1k": round(e_0_1k, 6),
        "e_1_2k": round(e_1_2k, 6),
        "e_2_4k": round(e_2_4k, 6),
        "e_4_6k": round(e_4_6k, 6),
        "e_6_7k": round(e_6_7k, 6),
        "e_7_8k": round(e_7_8k, 6),
        "e_4_8k": round(e_4_8k, 6),
        "hf_steepness_db": round(hf_steepness_db, 4),
    }


def make_models(seed: int) -> dict[str, object]:
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5, random_state=seed, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=3, random_state=seed
        ),
    }


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    pr = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    return {
        "n": int(len(y_true)),
        "positives_fake": int((y_true == 1).sum()),
        "negatives_real": int((y_true == 0).sum()),
        "roc_auc": round(roc, 5) if roc is not None else None,
        "pr_auc": round(pr, 5) if pr is not None else None,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def extract_feature_importance(model_name: str, fitted_model: object, feat_cols: list[str]) -> list[dict]:
    if model_name == "logistic_regression":
        coefs = fitted_model.named_steps["clf"].coef_[0]
        pairs = [{"feature": f, "importance_abs": round(float(abs(c)), 5), "signed_coef": round(float(c), 5)} for f, c in zip(feat_cols, coefs)]
        return sorted(pairs, key=lambda d: -d["importance_abs"])
    imps = fitted_model.feature_importances_
    pairs = [{"feature": f, "importance": round(float(imp), 5)} for f, imp in zip(feat_cols, imps)]
    return sorted(pairs, key=lambda d: -d["importance"])


def evaluate_feature_suite(
    suite_name: str,
    feat_cols: list[str],
    tr_df: pd.DataFrame,
    val_unbal_df: pd.DataFrame,
    val_bal_mask: np.ndarray,
    seed: int,
    save_oof_and_val: bool = False,
) -> tuple[dict, pd.DataFrame | None, pd.DataFrame | None]:
    """Run 5-fold GroupKFold on balanced train and evaluate on balanced + unbalanced val."""
    # Explicit anti-leakage guard: verify no waveform/content/target columns in feat_cols
    forbidden = {"label", "y", "corpus", "generator", "generator_type", "window_path", "source_clip_id", "split", "split_group_id"}
    assert not (set(feat_cols) & forbidden), f"Forbidden features in suite: {set(feat_cols) & forbidden}"

    X_tr = tr_df[feat_cols].to_numpy(dtype=np.float64)
    y_tr = tr_df["y"].to_numpy(dtype=int)
    g_tr = tr_df["split_group_id"].to_numpy()

    X_vu = val_unbal_df[feat_cols].to_numpy(dtype=np.float64)
    y_vu = val_unbal_df["y"].to_numpy(dtype=int)

    gkf = GroupKFold(n_splits=5)
    fold_splits = list(gkf.split(X_tr, y_tr, groups=g_tr))
    for f_i, (fit_idx, hold_idx) in enumerate(fold_splits):
        assert len(set(g_tr[fit_idx]) & set(g_tr[hold_idx])) == 0, f"GroupKFold group leak in fold {f_i}"

    models = make_models(seed)
    suite_res = {"feature_count": len(feat_cols), "features": feat_cols, "models": {}}

    oof_preds = pd.DataFrame({"window_id": tr_df["window_id"].values})
    val_preds = pd.DataFrame({"window_id": val_unbal_df["window_id"].values})

    for m_name, model in models.items():
        oof_prob = np.zeros(len(tr_df), dtype=np.float64)
        fold_metrics = []
        for f_i, (fit_idx, hold_idx) in enumerate(fold_splits, 1):
            m_clone = make_models(seed)[m_name]
            m_clone.fit(X_tr[fit_idx], y_tr[fit_idx])
            p_hold = m_clone.predict_proba(X_tr[hold_idx])[:, 1]
            oof_prob[hold_idx] = p_hold
            fm = compute_binary_metrics(y_tr[hold_idx], p_hold)
            fm["fold"] = f_i
            fm["train_groups"] = int(len(set(g_tr[fit_idx])))
            fm["hold_groups"] = int(len(set(g_tr[hold_idx])))
            fold_metrics.append(fm)

        oof_overall = compute_binary_metrics(y_tr, oof_prob)

        # Fit on full balanced train and evaluate on held-out val
        full_model = model
        full_model.fit(X_tr, y_tr)
        val_prob_unbal = full_model.predict_proba(X_vu)[:, 1]
        val_unbal_metrics = compute_binary_metrics(y_vu, val_prob_unbal)
        val_bal_metrics = compute_binary_metrics(y_vu[val_bal_mask], val_prob_unbal[val_bal_mask])

        if save_oof_and_val:
            oof_preds[f"{suite_name}__{m_name}_prob"] = np.round(oof_prob, 6)
            val_preds[f"{suite_name}__{m_name}_prob"] = np.round(val_prob_unbal, 6)

        # Separate evaluation on FireRedTTS vs linked non-FireRedTTS in val (using REAL val as negatives)
        real_val_mask = val_unbal_df["label"].values == "real"
        fr_mask = val_unbal_df["generator"].values == "FireRedTTS"
        other_fake_mask = (val_unbal_df["label"].values == "fake") & (~fr_mask)

        fr_vs_real = compute_binary_metrics(y_vu[fr_mask | real_val_mask], val_prob_unbal[fr_mask | real_val_mask])
        non_fr_vs_real = compute_binary_metrics(y_vu[other_fake_mask | real_val_mask], val_prob_unbal[other_fake_mask | real_val_mask])

        # Per-corpus and per-generator prediction summaries on unbalanced val
        val_tmp = val_unbal_df[["label", "corpus", "generator_type", "generator"]].copy()
        val_tmp["prob"] = val_prob_unbal
        val_tmp["pred"] = (val_prob_unbal >= 0.5).astype(int)
        val_tmp["correct"] = (val_tmp["pred"] == y_vu).astype(int)

        per_corpus = {}
        for c, grp in val_tmp.groupby("corpus"):
            per_corpus[c] = {
                "n": int(len(grp)),
                "true_label": grp["label"].iloc[0],
                "accuracy": round(float(grp["correct"].mean()), 5),
                "mean_fake_prob": round(float(grp["prob"].mean()), 5),
                "fpr_if_real": round(float(grp["pred"].mean()), 5) if grp["label"].iloc[0] == "real" else None,
            }

        per_gen = []
        for (gt, gen), grp in val_tmp[val_tmp["label"] == "fake"].groupby(["generator_type", "generator"]):
            per_gen.append({
                "generator_type": gt,
                "generator": gen,
                "n_val_unbalanced": int(len(grp)),
                "fake_recall_at_0.5": round(float(grp["correct"].mean()), 5),
                "mean_fake_prob": round(float(grp["prob"].mean()), 5),
            })

        suite_res["models"][m_name] = {
            "train_groupkfold_5_oof": oof_overall,
            "train_groupkfold_folds": fold_metrics,
            "val_balanced_11536": val_bal_metrics,
            "val_unbalanced_16474": val_unbal_metrics,
            "val_unbalanced_fireredtts_vs_real": fr_vs_real,
            "val_unbalanced_non_fireredtts_vs_real": non_fr_vs_real,
            "feature_importance_top15": extract_feature_importance(m_name, full_model, feat_cols)[:15],
            "val_unbalanced_per_corpus": per_corpus,
            "val_unbalanced_per_generator": per_gen,
        }

    return suite_res, (oof_preds if save_oof_and_val else None), (val_preds if save_oof_and_val else None)


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_step4_shortcut_audit", cfg["paths"]["logs_dir"])

    # Record exact installed library versions
    pkg_versions = {}
    for pkg in ("sklearn", "scipy", "numpy", "pandas", "soundfile", "torch", "torchaudio", "joblib", "threadpoolctl"):
        mod = importlib.import_module(pkg)
        pkg_versions[pkg] = getattr(mod, "__version__", "unknown")
    logger.info(f"Package versions: {pkg_versions}")

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    all_w_path = manifests_dir / "speechfake_step3b_all_windows_manifest.csv"
    s3a_path = manifests_dir / "speechfake_step3a_split_manifest.csv"
    v2_path = manifests_dir / "speechfake_step2_v2_manifest.csv"
    feat_csv_path = manifests_dir / "speechfake_step4_shortcut_features.csv"

    df = pd.read_csv(all_w_path, keep_default_na=False)
    df_s3a = pd.read_csv(s3a_path, keep_default_na=False)

    if args.reuse_features and feat_csv_path.exists():
        feat_df = pd.read_csv(feat_csv_path, keep_default_na=False)
        logger.info(f"Reused {len(feat_df):,} precomputed feature rows from {feat_csv_path}")
    else:
        v2_refill = pd.read_csv(v2_path, usecols=["csv_rel_path", "is_refill"], keep_default_na=False)
        refill_map = dict(zip(v2_refill["csv_rel_path"], v2_refill["is_refill"]))
        df["is_refill"] = df["source_clip_id"].map(refill_map).fillna("False")
        logger.info(f"Loaded {len(df):,} Step 3B windows from {all_w_path} (0 audio modifications)")

        # 1. Extract acoustic summary features across ALL 53,450 windows
        records = df.to_dict(orient="records")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            extracted = list(
                tqdm(pool.map(extract_window_summary, records, chunksize=128), total=len(records), desc="Step 4 Acoustic Summary Scan")
            )

        feat_extracted_df = pd.DataFrame(extracted)
        assert (feat_extracted_df["window_id"] == df["window_id"]).all()

        keep_meta_cols = [
            "window_id", "window_path", "source_clip_id", "split_group_id", "split",
            "label", "corpus", "generator_type", "generator", "voice_role",
            "selected_in_balanced", "window_index", "windows_from_source", "window_duration_sec",
            "original_duration", "measured_duration", "post_trim_duration_50dB", "actual_trimmed_duration",
            "original_sample_rate", "window_active_rms_db", "window_peak_limited", "is_refill",
        ]
        feat_df = pd.concat([df[keep_meta_cols], feat_extracted_df.drop(columns=["window_id"])], axis=1)
        assert len(feat_df.columns) == len(set(feat_df.columns)), "Duplicate columns detected"
        feat_df["window_peak_limited"] = (feat_df["window_peak_limited"].astype(str).str.lower() == "true").astype(int)
        feat_df["is_refill_int"] = (feat_df["is_refill"].astype(str).str.lower() == "true").astype(int)
        feat_df.to_csv(feat_csv_path, index=False)
        logger.info(f"Saved 53,450-window metadata feature manifest -> {feat_csv_path}")

    feat_df["window_peak_limited"] = feat_df["window_peak_limited"].astype(int)
    feat_df["is_refill_int"] = feat_df["is_refill_int"].astype(int)
    feat_df["selected_in_balanced_bool"] = feat_df["selected_in_balanced"].astype(str).str.lower() == "true"
    feat_df["y"] = (feat_df["label"] == "fake").astype(int)
    for c in ["original_duration", "actual_trimmed_duration", "window_active_rms_db"]:
        feat_df[c] = feat_df[c].astype(float)
    for c in ["windows_from_source", "window_index", "original_sample_rate"]:
        feat_df[c] = feat_df[c].astype(int)

    # Partition train (balanced 24,426) and val (unbalanced 16,474; balanced mask 11,536)
    tr_bal = feat_df[(feat_df["split"] == "train") & feat_df["selected_in_balanced_bool"]].copy().reset_index(drop=True)
    val_unbal = feat_df[feat_df["split"] == "val"].copy().reset_index(drop=True)
    val_bal_mask = val_unbal["selected_in_balanced_bool"].to_numpy()
    assert len(tr_bal) == 24426 and len(val_unbal) == 16474 and int(val_bal_mask.sum()) == 11536

    # 2. Univariate feature ROC-AUC & real corpus vs fake distributions (balanced train)
    univariate_auc = []
    for fcol in TIER2_FEATURES:
        vals = tr_bal[fcol].to_numpy(dtype=float)
        if np.std(vals) == 0:
            auc_val = 0.5
        else:
            raw_auc = float(roc_auc_score(tr_bal["y"], vals))
            auc_val = max(raw_auc, 1.0 - raw_auc)
        univariate_auc.append({
            "feature": fcol,
            "abs_roc_auc": round(auc_val, 5),
            "real_mean": round(float(tr_bal.loc[tr_bal["y"] == 0, fcol].mean()), 5),
            "fake_mean": round(float(tr_bal.loc[tr_bal["y"] == 1, fcol].mean()), 5),
            "commonvoice_mean": round(float(tr_bal.loc[tr_bal["corpus"] == "CommonVoice", fcol].mean()), 5),
            "libritts_vctk_mean": round(float(tr_bal.loc[tr_bal["corpus"].isin(["LibriTTS", "VCTK"]), fcol].mean()), 5),
        })
    univariate_auc.sort(key=lambda d: -d["abs_roc_auc"])

    # 3. Evaluate Tier 1 (Primary Signal-Summary Baseline) and Tier 2 (+ Pipeline Metadata)
    tier1_res, t1_oof, t1_val = evaluate_feature_suite(
        "tier1_acoustic_summary", TIER1_ACOUSTIC_FEATURES, tr_bal, val_unbal, val_bal_mask, seed, save_oof_and_val=True
    )
    tier2_res, t2_oof, t2_val = evaluate_feature_suite(
        "tier2_acoustic_plus_pipeline", TIER2_FEATURES, tr_bal, val_unbal, val_bal_mask, seed, save_oof_and_val=True
    )

    # Save reproducible predictions table (train OOF + val)
    pred_tr = tr_bal[["window_id", "split", "split_group_id", "label", "corpus", "generator_type", "generator", "selected_in_balanced_bool"]].copy()
    pred_tr = pred_tr.merge(t1_oof, on="window_id").merge(t2_oof, on="window_id")
    pred_va = val_unbal[["window_id", "split", "split_group_id", "label", "corpus", "generator_type", "generator", "selected_in_balanced_bool"]].copy()
    pred_va = pred_va.merge(t1_val, on="window_id").merge(t2_val, on="window_id")
    preds_all = pd.concat([pred_tr, pred_va], ignore_index=True)
    preds_csv_path = manifests_dir / "speechfake_step4_predictions.csv"
    preds_all.to_csv(preds_csv_path, index=False)

    # 4. Normalization / Peak-Limiting Artifact Analysis
    norm_only_res, _, _ = evaluate_feature_suite(
        "norm_only", NORM_ONLY_FEATURES, tr_bal, val_unbal, val_bal_mask, seed, save_oof_and_val=False
    )
    peak_lim_rates = {
        "by_label": feat_df.groupby("label")["window_peak_limited"].mean().round(5).to_dict(),
        "by_corpus": feat_df.groupby("corpus")["window_peak_limited"].mean().round(5).to_dict(),
        "by_generator_type": feat_df.groupby("generator_type")["window_peak_limited"].mean().round(5).to_dict(),
    }

    # 5. Quantify 2.0-second selection bias by generator (Step 3A -> Step 3B)
    df_s3a["post_trim"] = df_s3a["post_trim_duration_50dB"].astype(float)
    surv_clip_ids = set(df["source_clip_id"])
    bal_clip_ids = set(df.loc[df["selected_in_balanced"].astype(str).str.lower() == "true", "source_clip_id"])
    sel_bias_rows = []
    for (lbl, gt, gen), grp in df_s3a.groupby(["label", "generator_type", "generator"]):
        surv = grp[grp["source_clip_id"].isin(surv_clip_ids)]
        bal = grp[grp["source_clip_id"].isin(bal_clip_ids)]
        sel_bias_rows.append({
            "label": lbl,
            "generator_type": gt,
            "generator": gen,
            "step3a_clips": int(len(grp)),
            "step3b_surviving_clips": int(len(surv)),
            "survival_pct": round(100.0 * len(surv) / len(grp), 2),
            "before_median_post_trim_s": round(float(grp["post_trim"].median()), 3),
            "after_surviving_median_post_trim_s": round(float(surv["post_trim"].median()), 3) if len(surv) else 0.0,
            "after_balanced_median_post_trim_s": round(float(bal["post_trim"].median()), 3) if len(bal) else 0.0,
        })

    # 6. Compare Corpus Identity vs Generator Identity Predictability (using Tier-1 acoustic features, GroupKFold)
    def eval_multiclass_task(sub_df: pd.DataFrame, target_col: str, task_label: str) -> dict:
        X = sub_df[TIER1_ACOUSTIC_FEATURES].to_numpy(dtype=np.float64)
        y = sub_df[target_col].to_numpy()
        g = sub_df["split_group_id"].to_numpy()
        gkf = GroupKFold(n_splits=5)
        oof = np.empty(len(sub_df), dtype=object)
        for fit_i, hold_i in gkf.split(X, y, groups=g):
            clf = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5, random_state=seed, n_jobs=-1)
            clf.fit(X[fit_i], y[fit_i])
            oof[hold_i] = clf.predict(X[hold_i])
        n_cls = int(sub_df[target_col].nunique())
        return {
            "task": task_label,
            "n_rows": int(len(sub_df)),
            "n_classes": n_cls,
            "chance_accuracy": round(1.0 / n_cls, 4),
            "groupkfold_accuracy": round(float(accuracy_score(y, oof)), 5),
        }

    corpus_vs_gen = {
        "real_corpus_3class_cv_lt_vctk": eval_multiclass_task(tr_bal[tr_bal["label"] == "real"], "corpus", "CommonVoice vs LibriTTS vs VCTK (REAL only)"),
        "fake_category_3class_nv_tts_vc": eval_multiclass_task(tr_bal[tr_bal["label"] == "fake"], "generator_type", "NV vs TTS vs VC (FAKE only)"),
        "fake_stream_29class_in_train": eval_multiclass_task(
            tr_bal[tr_bal["label"] == "fake"].assign(stream=lambda d: d["generator_type"] + "|" + d["generator"]),
            "stream",
            "29 individual FAKE generators in train",
        ),
    }

    # 7. Mitigation Experiments (non-destructive evaluation preserving unmitigated Tier 1 & Tier 2 baselines)
    mitigation_m1_feats = [f for f in TIER1_ACOUSTIC_FEATURES if f not in HF_CUTOFF_FEATURES]
    mitigation_m2_feats = [f for f in TIER1_ACOUSTIC_FEATURES if f not in (HF_CUTOFF_FEATURES | SILENCE_NORM_FEATURES)]

    m1_res, _, _ = evaluate_feature_suite("mitigation_m1_drop_hf_cutoff", mitigation_m1_feats, tr_bal, val_unbal, val_bal_mask, seed)
    m2_res, _, _ = evaluate_feature_suite("mitigation_m2_drop_hf_and_silence_norm", mitigation_m2_feats, tr_bal, val_unbal, val_bal_mask, seed)

    # Mitigation M3: REAL corpus subgroup diagnostic (exclude CommonVoice MP3 -> compare LibriTTS+VCTK vs CommonVoice-only)
    tr_no_cv = tr_bal[tr_bal["corpus"] != "CommonVoice"].copy().reset_index(drop=True)
    va_no_cv = val_unbal[val_unbal["corpus"] != "CommonVoice"].copy().reset_index(drop=True)
    va_no_cv_bal = va_no_cv["selected_in_balanced_bool"].to_numpy()
    m3_no_cv_res, _, _ = evaluate_feature_suite("subgroup_no_commonvoice_lt_vctk_real_only", TIER1_ACOUSTIC_FEATURES, tr_no_cv, va_no_cv, va_no_cv_bal, seed)

    tr_cv_only = tr_bal[(tr_bal["corpus"] == "CommonVoice") | (tr_bal["label"] == "fake")].copy().reset_index(drop=True)
    va_cv_only = val_unbal[(val_unbal["corpus"] == "CommonVoice") | (val_unbal["label"] == "fake")].copy().reset_index(drop=True)
    va_cv_only_bal = va_cv_only["selected_in_balanced_bool"].to_numpy()
    m3_cv_only_res, _, _ = evaluate_feature_suite("subgroup_commonvoice_real_only", TIER1_ACOUSTIC_FEATURES, tr_cv_only, va_cv_only, va_cv_only_bal, seed)

    max_tier1_val_auc = max(v["val_balanced_11536"]["roc_auc"] for v in tier1_res["models"].values())
    runtime_sec = round(time.perf_counter() - t0, 2)

    report = {
        "stage": "Overall Stage 3 — SpeechFake Step 4: Shortcut Re-measurement and Metadata-Only Classifier",
        "status": "complete_waiting_for_overall_stage4_approval",
        "seed": seed,
        "runtime_seconds": runtime_sec,
        "installed_package_versions": pkg_versions,
        "audit_guarantees": {
            "audio_modified": False,
            "splits_modified": False,
            "forbidden_features_excluded": ["raw_waveforms", "spectrograms", "mfccs", "lfccs", "embeddings", "corpus_label", "generator_label"],
            "group_kfold_column": "split_group_id",
            "n_folds": 5,
            "train_balanced_rows": int(len(tr_bal)),
            "val_balanced_rows": int(val_bal_mask.sum()),
            "val_unbalanced_rows": int(len(val_unbal)),
            "max_tier1_val_balanced_roc_auc": max_tier1_val_auc,
            "exceeds_0.60_threshold": bool(max_tier1_val_auc > 0.60),
        },
        "univariate_feature_ranking_top20": univariate_auc[:20],
        "tier1_acoustic_summary_baseline": tier1_res,
        "tier2_acoustic_plus_pipeline_baseline": tier2_res,
        "normalization_and_peak_limiting_audit": {
            "peak_limited_rates": peak_lim_rates,
            "normalization_only_classifier_results": norm_only_res,
        },
        "selection_bias_2s_by_generator": sel_bias_rows,
        "corpus_vs_generator_predictability": corpus_vs_gen,
        "mitigation_experiments": {
            "m1_drop_hf_cutoff_gt_6khz_features": m1_res,
            "m2_drop_hf_and_silence_norm_features": m2_res,
            "m3_subgroup_excluding_commonvoice_lt_vctk_only": m3_no_cv_res,
            "m3_subgroup_commonvoice_real_only": m3_cv_only_res,
        },
        "outputs": {
            "shortcut_features_csv": str(feat_csv_path),
            "predictions_csv": str(preds_csv_path),
            "log_path": str(log_path),
        },
    }

    rep_path = manifests_dir / "speechfake_step4_shortcut_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        f"Overall Stage 3 / Step 4 complete in {runtime_sec}s | max Tier-1 val_bal ROC-AUC={max_tier1_val_auc} -> {rep_path}"
    )


if __name__ == "__main__":
    main()
