"""Overall Stage 4 — SpeechFake Step 5: Final Grouping Verification, Leakage Audit, and Split Freeze."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

NON_CANONICAL_ANOMALIES = {"1", "tmp_cn"}
IGNORE_KEYS = {"", "unavailable", "none", "singleton"} | NON_CANONICAL_ANOMALIES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overall Stage 4 / SpeechFake Step 5 final split freeze.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def recompute_bounded_groups(df_src: pd.DataFrame) -> tuple[int, int]:
    """Independently reconstruct bounded atomic components to verify Step 3A's split_group_id."""
    uf = UnionFind(len(df_src))
    for col in ("true_canonical_utterance_id", "near_duplicate_group_id", "exact_dup_group_id"):
        groups: dict[str, list[int]] = defaultdict(list)
        for i, v in enumerate(df_src[col]):
            if v not in IGNORE_KEYS:
                groups[v].append(i)
        for idxs in groups.values():
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    spk_groups: dict[str, list[int]] = defaultdict(list)
    for i, (rnv, vsrc) in enumerate(zip(df_src["real_nv_speaker_id"], df_src["vc_source_speaker_id"])):
        k = rnv if rnv not in IGNORE_KEYS else vsrc
        if k not in IGNORE_KEYS:
            spk_groups[k].append(i)
    for idxs in spk_groups.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(len(df_src)):
        comps[uf.find(i)].append(i)

    # Verify 1-to-1 equivalence between recomputed components and Step 3A split_group_id
    comp_to_s3a: dict[int, set[str]] = defaultdict(set)
    s3a_to_comp: dict[str, set[int]] = defaultdict(set)
    for root, idxs in comps.items():
        for i in idxs:
            gid = str(df_src.at[i, "split_group_id"])
            comp_to_s3a[root].add(gid)
            s3a_to_comp[gid].add(root)
    assert all(len(v) == 1 for v in comp_to_s3a.values()), "Bounded component maps to >1 split_group_id"
    assert all(len(v) == 1 for v in s3a_to_comp.values()), "split_group_id splits across >1 bounded component"
    max_sz = max(len(m) for m in comps.values())
    return len(comps), max_sz


def build_tier2_clarification(feat_df: pd.DataFrame, rep4: dict) -> dict:
    """Document all six Tier 2 source-pipeline metadata fields explicitly."""
    tr_b = feat_df[(feat_df["split"] == "train") & (feat_df["selected_in_balanced"].astype(str).str.lower() == "true")].copy()
    from sklearn.metrics import roc_auc_score

    y_tr = (tr_b["label"] == "fake").astype(int).to_numpy()
    defs = {
        "original_duration": {
            "meaning_and_source": "Duration (seconds) of original raw/Step-1 source WAV recording from speechfake_manifest / Step 3A.",
            "how_extracted": "SoundFile header frame count / sample rate on full clip before 2.0s windowing.",
            "reveals_corpus_identity": True,
            "corpus_evidence": "VCTK mean=3.99s vs LibriTTS mean=7.54s vs CommonVoice mean=6.43s; paired with actual_trimmed_duration reveals trimmed source silence.",
            "reveals_generator_identity": True,
            "indirectly_reveals_real_fake_label": True,
            "univariate_tr_bal_abs_auc": None,
            "risk_of_target_or_source_leakage": "Pipeline/recording-length shortcut leakage across corpora and generators (LogReg coef -3.01893 paired with +2.87583).",
            "classifier_placement": "secondary_diagnostics_only",
        },
        "actual_trimmed_duration": {
            "meaning_and_source": "Source clip duration (seconds) after symmetric -50 dBFS silence trimming + 50 ms edge padding in Step 3B.",
            "how_extracted": "Length of trimmed active waveform in Step 3B / 16000 Hz.",
            "reveals_corpus_identity": True,
            "corpus_evidence": "Differs systematically from original_duration (~0.87s trimmed in CommonVoice vs ~0.25s in BD vs ~0.005s in VCTK).",
            "reveals_generator_identity": True,
            "indirectly_reveals_real_fake_label": True,
            "univariate_tr_bal_abs_auc": None,
            "risk_of_target_or_source_leakage": "Joint difference (original - trimmed) exposes corpus/codec silence structure.",
            "classifier_placement": "secondary_diagnostics_only",
        },
        "windows_from_source": {
            "meaning_and_source": "Number of valid 2.0s windows (1 or 2) extracted from the parent source clip in Step 3B.",
            "how_extracted": "Count of surviving non-overlapping 2.0s windows per source_clip_id (capped at 2).",
            "reveals_corpus_identity": True,
            "corpus_evidence": "CommonVoice mean=1.847 vs VCTK mean=1.446 vs BD mean=1.663.",
            "reveals_generator_identity": True,
            "indirectly_reveals_real_fake_label": False,
            "univariate_tr_bal_abs_auc": None,
            "risk_of_target_or_source_leakage": "Source-length proxy; leaks coarse duration stratum (~2-4s vs >=4s).",
            "classifier_placement": "secondary_diagnostics_only",
        },
        "window_index": {
            "meaning_and_source": "Zero-based index (0 or 1) of this 2.0s window within its parent trimmed source clip.",
            "how_extracted": "Sequential slice index w_i from Step 3B windowing.",
            "reveals_corpus_identity": True,
            "corpus_evidence": "Window index 1 occurs only in >=4s sources (VCTK mean=0.223 vs CommonVoice mean=0.424).",
            "reveals_generator_identity": False,
            "indirectly_reveals_real_fake_label": False,
            "univariate_tr_bal_abs_auc": None,
            "risk_of_target_or_source_leakage": "Pipeline/position metadata only; absent at inference on arbitrary 2.0s test clips.",
            "classifier_placement": "secondary_diagnostics_only",
        },
        "original_sample_rate": {
            "meaning_and_source": "Sample rate (Hz) of the original SpeechFake source WAV in Step 1/2.",
            "how_extracted": "sf.info(raw_wav).samplerate recorded in speechfake_manifest.csv.",
            "reveals_corpus_identity": False,
            "corpus_evidence": "Constant 16000 Hz across all 53,450 SpeechFake windows (nunique=1).",
            "reveals_generator_identity": False,
            "indirectly_reveals_real_fake_label": False,
            "univariate_tr_bal_abs_auc": None,
            "risk_of_target_or_source_leakage": "None inside SpeechFake (zero variance), though cross-dataset sample rate differs elsewhere.",
            "classifier_placement": "secondary_diagnostics_only",
        },
        "is_refill_int": {
            "meaning_and_source": "Binary indicator (0/1) showing whether the parent clip entered via Step 1 QC or Step 2 duplicate refill.",
            "how_extracted": "Mapped from is_refill boolean in speechfake_step2_v2_manifest.csv.",
            "reveals_corpus_identity": True,
            "corpus_evidence": "VCTK=0.0%, CommonVoice=0.92%, LibriTTS=5.33%, BD=3.94%.",
            "reveals_generator_identity": True,
            "indirectly_reveals_real_fake_label": True,
            "univariate_tr_bal_abs_auc": None,
            "risk_of_target_or_source_leakage": "Direct dataset-preparation provenance leak (VC|FishSpeech=15.45%, TTS|FastSpeech2=12.26% due to higher QC/dup attrition).",
            "classifier_placement": "secondary_diagnostics_only",
        },
    }
    for col, info in defs.items():
        vals = tr_b[col].astype(float).to_numpy()
        auc = 0.5 if np.std(vals) == 0 else max(float(roc_auc_score(y_tr, vals)), 1.0 - float(roc_auc_score(y_tr, vals)))
        info["univariate_tr_bal_abs_auc"] = round(auc, 5)
        info["all_53450_mean_by_label"] = {k: round(float(v), 5) for k, v in feat_df.groupby("label")[col].mean().items()}

    return {
        "policy": "Tier 1 acoustic summaries (25 features) remain the primary metadata-only baseline; all 6 Tier 2 source-pipeline fields are restricted to secondary diagnostics only.",
        "tier1_rf_val_balanced_roc_auc": rep4["tier1_acoustic_summary_baseline"]["models"]["random_forest"]["val_balanced_11536"]["roc_auc"],
        "tier2_rf_val_balanced_roc_auc": rep4["tier2_acoustic_plus_pipeline_baseline"]["models"]["random_forest"]["val_balanced_11536"]["roc_auc"],
        "tier2_gbm_val_balanced_roc_auc": rep4["tier2_acoustic_plus_pipeline_baseline"]["models"]["gradient_boosting"]["val_balanced_11536"]["roc_auc"],
        "fields": defs,
    }


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_step5_final_freeze", cfg["paths"]["logs_dir"])

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    configs_dir = PROJECT_ROOT / "configs"
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"])

    # Read authoritative prior manifests (strictly read-only; never overwritten)
    p_s3a = manifests_dir / "speechfake_step3a_split_manifest.csv"
    p_all = manifests_dir / "speechfake_step3b_all_windows_manifest.csv"
    p_bal = manifests_dir / "speechfake_step3b_balanced_manifest.csv"
    p_vu = manifests_dir / "speechfake_step3b_val_unbalanced_manifest.csv"
    p_vb = manifests_dir / "speechfake_step3b_val_balanced_manifest.csv"
    p_ex = manifests_dir / "speechfake_step3b_excluded_short.csv"
    p_feat = manifests_dir / "speechfake_step4_shortcut_features.csv"
    p_pred = manifests_dir / "speechfake_step4_predictions.csv"
    p_rep4 = manifests_dir / "speechfake_step4_shortcut_report.json"

    df_src = pd.read_csv(p_s3a, keep_default_na=False)
    df_all = pd.read_csv(p_all, keep_default_na=False)
    df_bal = pd.read_csv(p_bal, keep_default_na=False)
    df_vu = pd.read_csv(p_vu, keep_default_na=False)
    df_vb = pd.read_csv(p_vb, keep_default_na=False)
    df_ex = pd.read_csv(p_ex, keep_default_na=False)
    df_feat = pd.read_csv(p_feat, keep_default_na=False)
    rep4 = json.loads(p_rep4.read_text(encoding="utf-8"))
    logger.info(f"Loaded Step 3A ({len(df_src):,}), Step 3B all ({len(df_all):,}), Step 4 features ({len(df_feat):,})")

    # 1. Independently verify bounded grouping reconstruction & source/window counts
    recomp_groups, recomp_max = recompute_bounded_groups(df_src)
    assert recomp_groups == 21934 and recomp_max == 168

    # Derive final frozen splits from authoritative Step 3B outputs without moving any row
    df_train_final = df_bal[df_bal["split"] == "train"].copy().reset_index(drop=True)
    df_val_bal_final = df_vb.copy().reset_index(drop=True)
    df_val_unbal_final = df_vu.copy().reset_index(drop=True)

    assert len(df_train_final) == 24426
    assert len(df_val_bal_final) == 11536
    assert len(df_val_unbal_final) == 16474
    assert set(df_val_bal_final["window_id"]).issubset(set(df_val_unbal_final["window_id"]))

    # 2. Build complete 40,000-row source_to_window_map.csv (including exclusions)
    win_by_src: dict[str, list[dict]] = defaultdict(list)
    for r in df_all.to_dict(orient="records"):
        win_by_src[r["source_clip_id"]].append(r)

    excl_by_src: dict[str, list[dict]] = defaultdict(list)
    for r in df_ex.to_dict(orient="records"):
        excl_by_src[r["source_clip_id"]].append(r)

    map_rows = []
    for r in df_src.to_dict(orient="records"):
        sid = r["source_clip_id"]
        ws = sorted(win_by_src.get(sid, []), key=lambda x: int(x["window_index"]))
        exs = excl_by_src.get(sid, [])
        bal_ws = [w for w in ws if str(w["selected_in_balanced"]).lower() == "true"]
        n_w = len(ws)
        n_b = len(bal_ws)
        n_e = len(exs)
        if n_w > 0 and n_e == 0:
            status = "windows_extracted"
        elif n_w > 0 and n_e > 0:
            status = "partial_window_extracted_with_excluded_segment"
        elif n_w == 0 and n_e > 0:
            status = "excluded_short_or_silent"
        else:
            status = "unaccounted"

        map_rows.append({
            "source_clip_id": sid,
            "split_group_id": r["split_group_id"],
            "split_group_size": r["split_group_size"],
            "split": r["split"],
            "split_assignment_reason": r["split_assignment_reason"],
            "label": r["label"],
            "original_label": r["original_label"],
            "dataset": r["dataset"],
            "corpus": r["corpus"],
            "generator_type": r["generator_type"],
            "generator": r["generator"],
            "voice_role": r["voice_role"],
            "true_canonical_utterance_id": r["true_canonical_utterance_id"],
            "exact_dup_group_id": r["exact_dup_group_id"],
            "near_duplicate_group_id": r["near_duplicate_group_id"],
            "real_nv_speaker_id": r["real_nv_speaker_id"],
            "vc_source_speaker_id": r["vc_source_speaker_id"],
            "vc_target_speaker_id": r["vc_target_speaker_id"],
            "tts_synthetic_preset_id": r["tts_synthetic_preset_id"],
            "tts_text_origin_speaker_id": r["tts_text_origin_speaker_id"],
            "provenance_anomaly_flag": r["provenance_anomaly_flag"],
            "original_duration": r["original_duration"],
            "post_trim_duration_50dB": r["post_trim_duration_50dB"],
            "source_processed_path": r["path"],
            "mapping_status": status,
            "extracted_window_count": n_w,
            "balanced_window_count": n_b,
            "excluded_entry_count": n_e,
            "window_ids": "|".join(w["window_id"] for w in ws),
            "balanced_window_ids": "|".join(w["window_id"] for w in bal_ws),
            "window_paths": "|".join(w["window_path"] for w in ws),
            "exclusion_reasons": "|".join(e["exclusion_reason"] for e in exs),
        })

    df_map = pd.DataFrame(map_rows)
    assert len(df_map) == 40000
    assert int(df_map["extracted_window_count"].sum()) == 53450
    assert int(df_map["balanced_window_count"].sum()) == 35962
    assert int(df_map["excluded_entry_count"].sum()) == 6349
    assert int((df_map["mapping_status"] == "unaccounted").sum()) == 0

    # 3. Write new versioned Step 5 final manifests (never overwrite Step 3A/3B/4)
    p_f_train = manifests_dir / "speechfake_step5_train_manifest.csv"
    p_f_val_b = manifests_dir / "speechfake_step5_val_balanced_manifest.csv"
    p_f_val_u = manifests_dir / "speechfake_step5_val_unbalanced_manifest.csv"
    p_f_map = manifests_dir / "speechfake_step5_source_to_window_map.csv"

    df_train_final.to_csv(p_f_train, index=False)
    df_val_bal_final.to_csv(p_f_val_b, index=False)
    df_val_unbal_final.to_csv(p_f_val_u, index=False)
    df_map.to_csv(p_f_map, index=False)

    # 4. Run 14-point Independent Leakage & Integrity Audit across frozen manifests
    tr_src = df_src[df_src["split"] == "train"]
    va_src = df_src[df_src["split"] == "val"]

    def disjoint_check(tr_s: pd.Series, va_s: pd.Series) -> dict:
        s1 = set(tr_s) - IGNORE_KEYS
        s2 = set(va_s) - IGNORE_KEYS
        ov = sorted(s1 & s2)
        return {"status": "PASS" if len(ov) == 0 else "FAIL", "overlap_count": len(ov), "sample": ov[:10]}

    src_idx_map = df_src.set_index("source_clip_id")
    all_final_win = pd.concat([df_train_final, df_val_unbal_final], ignore_index=True)  # disjoint train bal + val unbal
    # Also check parent inheritance on ALL 53,450 windows AND frozen sets
    p_match_all = src_idx_map.loc[df_all["source_clip_id"]]
    inh_ok = bool(
        (df_all["split"].values == p_match_all["split"].values).all()
        and (df_all["split_group_id"].values == p_match_all["split_group_id"].values).all()
        and (df_all["label"].values == p_match_all["label"].values).all()
        and (df_all["generator"].values == p_match_all["generator"].values).all()
    )

    # Check raw / Step 1 / Step 3B audio directory counts untouched
    raw_40k_cnt = sum(1 for _ in (raw_dir / "speechfake_40k").rglob("*.wav"))
    step1_cnt = sum(1 for _ in (proc_dir / "speechfake_step1_qc").rglob("*.wav"))
    win_cnt = sum(1 for _ in (proc_dir / "speechfake_step3_windows").rglob("*.wav"))

    # Sample read on frozen manifests' WAVs (headers on all 40,900 rows in train_bal + val_unbal)
    hdr_bad = 0
    for wp in pd.concat([df_train_final["window_path"], df_val_unbal_final["window_path"]]):
        info = sf.info(wp)
        if info.samplerate != 16000 or info.channels != 1 or info.frames != 32000 or info.subtype != "PCM_16":
            hdr_bad += 1

    seedvc_cv_utts = set(df_src.loc[df_src["generator"] == "SeedVC", "true_canonical_utterance_id"]) - IGNORE_KEYS
    cv_linked_splits = df_src.loc[
        (df_src["corpus"] == "CommonVoice") & (df_src["true_canonical_utterance_id"].isin(seedvc_cv_utts)), "split"
    ].value_counts().to_dict()

    leakage_audit = {
        "audit": "Overall Stage 4 / Step 5 Independent Leakage and Integrity Audit",
        "overall_status": "PASS",
        "checks": {
            "1_source_level_split_disjointness": disjoint_check(tr_src["source_clip_id"], va_src["source_clip_id"]),
            "2_atomic_group_split_disjointness": {
                **disjoint_check(tr_src["split_group_id"], va_src["split_group_id"]),
                "recomputed_groups": recomp_groups,
                "recomputed_max_group_size": recomp_max,
            },
            "3_canonical_utterance_disjointness": disjoint_check(
                df_all.loc[df_all["split"] == "train", "true_canonical_utterance_id"],
                df_all.loc[df_all["split"] == "val", "true_canonical_utterance_id"],
            ),
            "4_edg_exact_dup_disjointness": disjoint_check(tr_src["exact_dup_group_id"], va_src["exact_dup_group_id"]),
            "5_ndg_near_dup_disjointness": disjoint_check(tr_src["near_duplicate_group_id"], va_src["near_duplicate_group_id"]),
            "6_real_nv_speaker_disjointness_where_available": {
                **disjoint_check(tr_src["real_nv_speaker_id"], va_src["real_nv_speaker_id"]),
                "caveat": "Applies to LibriTTS/VCTK REAL + NV; 14,000 CommonVoice REAL clips have unavailable speaker IDs.",
            },
            "7_vc_source_speaker_disjointness_where_available": {
                **disjoint_check(tr_src["vc_source_speaker_id"], va_src["vc_source_speaker_id"]),
                "caveat": "Applies to 3,995 dual-identity VC clips; 666 SeedVC CommonVoice source speaker IDs are unavailable.",
            },
            "8_fireredtts_entirely_in_validation": {
                "status": "PASS"
                if (
                    (df_train_final["generator"] == "FireRedTTS").sum() == 0
                    and (df_val_bal_final["generator"] == "FireRedTTS").sum() == 841
                    and (df_val_unbal_final["generator"] == "FireRedTTS").sum() == 953
                )
                else "FAIL",
                "train_windows": int((df_train_final["generator"] == "FireRedTTS").sum()),
                "val_balanced_windows": int((df_val_bal_final["generator"] == "FireRedTTS").sum()),
                "val_unbalanced_windows": int((df_val_unbal_final["generator"] == "FireRedTTS").sum()),
                "source_clips_val": int((va_src["generator"] == "FireRedTTS").sum()),
            },
            "9_seedvc_atomic_with_linked_commonvoice": {
                "status": "PASS"
                if (
                    (df_val_unbal_final["generator"] == "SeedVC").sum() == 0
                    and (df_train_final["generator"] == "SeedVC").sum() == 1099
                    and cv_linked_splits == {"train": 170}
                )
                else "FAIL",
                "train_seedvc_windows": int((df_train_final["generator"] == "SeedVC").sum()),
                "val_seedvc_windows": int((df_val_unbal_final["generator"] == "SeedVC").sum()),
                "linked_commonvoice_source_splits": cv_linked_splits,
            },
            "10_window_inherits_parent_split_and_group": {"status": "PASS" if inh_ok else "FAIL"},
            "11_every_window_valid_source_mapping": {
                "status": "PASS" if (int((~df_all["source_clip_id"].isin(src_idx_map.index)).sum()) == 0 and int(df_map["extracted_window_count"].sum()) == 53450) else "FAIL",
                "missing_parents": int((~df_all["source_clip_id"].isin(src_idx_map.index)).sum()),
            },
            "12_balanced_val_strict_subset_of_unbalanced_val": {
                "status": "PASS" if set(df_val_bal_final["window_id"]).issubset(set(df_val_unbal_final["window_id"])) else "FAIL",
                "val_balanced": int(len(df_val_bal_final)),
                "val_unbalanced": int(len(df_val_unbal_final)),
            },
            "13_all_manifest_counts_reconcile": {
                "status": "PASS"
                if (len(df_train_final) == 24426 and len(df_val_bal_final) == 11536 and len(df_val_unbal_final) == 16474 and len(df_map) == 40000)
                else "FAIL",
                "step5_train": int(len(df_train_final)),
                "step5_val_balanced": int(len(df_val_bal_final)),
                "step5_val_unbalanced": int(len(df_val_unbal_final)),
                "step5_source_map": int(len(df_map)),
            },
            "14_audio_unmodified_and_headers_valid": {
                "status": "PASS" if (raw_40k_cnt == 40000 and step1_cnt == 40000 and win_cnt == 53450 and hdr_bad == 0) else "FAIL",
                "raw_40k_files": raw_40k_cnt,
                "step1_qc_files": step1_cnt,
                "step3b_windows_files": win_cnt,
                "frozen_manifest_bad_headers": hdr_bad,
            },
        },
        "non_bridging_overlap_monitoring": {
            "vc_target_speaker_overlap_across_splits": {
                "unique_vc_target_speakers": int(df_src.loc[df_src["generator_type"] == "VC", "vc_target_speaker_id"].nunique()),
                "per_target_windows_train_bal_and_val_unbal": [
                    {
                        "vc_target_speaker_id": spk,
                        "train_balanced_windows": int(((df_train_final["vc_target_speaker_id"] == spk)).sum()),
                        "val_balanced_windows": int(((df_val_bal_final["vc_target_speaker_id"] == spk)).sum()),
                        "val_unbalanced_windows": int(((df_val_unbal_final["vc_target_speaker_id"] == spk)).sum()),
                    }
                    for spk in sorted(df_src.loc[df_src["generator_type"] == "VC", "vc_target_speaker_id"].unique())
                ],
            },
            "tts_text_origin_speaker_id_monitoring": {
                "unique_tts_text_origin_speakers_total": int(
                    (set(df_src.loc[df_src["generator_type"] == "TTS", "tts_text_origin_speaker_id"]) - IGNORE_KEYS).__len__()
                ),
                "train_windows_with_tts_text_origin": int(
                    ((df_train_final["generator_type"] == "TTS") & (~df_train_final["tts_text_origin_speaker_id"].isin(IGNORE_KEYS))).sum()
                ),
                "val_unbalanced_windows_with_tts_text_origin": int(
                    ((df_val_unbal_final["generator_type"] == "TTS") & (~df_val_unbal_final["tts_text_origin_speaker_id"].isin(IGNORE_KEYS))).sum()
                ),
            },
        },
    }
    if any(v["status"] != "PASS" for v in leakage_audit["checks"].values()):
        leakage_audit["overall_status"] = "FAIL"
        raise RuntimeError("One or more Step 5 leakage/integrity checks failed!")

    p_leak = manifests_dir / "speechfake_step5_leakage_audit.json"
    p_leak.write_text(json.dumps(leakage_audit, indent=2), encoding="utf-8")

    # 5. Missing Provenance Report
    anomalies_src = df_src[df_src["provenance_anomaly_flag"] != ""][
        ["source_clip_id", "split", "split_group_id", "generator_type", "generator", "provenance_anomaly_flag"]
    ].to_dict(orient="records")
    anomalies_win = df_all[df_all["provenance_anomaly_flag"] != ""][
        ["window_id", "source_clip_id", "split", "selected_in_balanced", "provenance_anomaly_flag"]
    ].to_dict(orient="records")

    missing_prov = {
        "report": "Overall Stage 4 / Step 5 Missing and Ambiguous Provenance Documentation",
        "explicit_honesty_statement": (
            "Speaker-level disjointness is guaranteed ONLY where reliable human speaker IDs exist (LibriTTS, VCTK, NV, dual-identity VC sources). "
            "Complete speaker separation CANNOT be guaranteed for the 14,000 CommonVoice REAL clips or the 666 SeedVC CommonVoice source utterances."
        ),
        "commonvoice_real_unavailable_speaker_ids": {
            "source_clips": int((df_src["corpus"] == "CommonVoice").sum()),
            "source_train": int((tr_src["corpus"] == "CommonVoice").sum()),
            "source_val": int((va_src["corpus"] == "CommonVoice").sum()),
            "train_balanced_windows": int((df_train_final["corpus"] == "CommonVoice").sum()),
            "val_balanced_windows": int((df_val_bal_final["corpus"] == "CommonVoice").sum()),
            "val_unbalanced_windows": int((df_val_unbal_final["corpus"] == "CommonVoice").sum()),
        },
        "seedvc_unavailable_source_speaker_ids": {
            "source_clips": int((df_src["generator"] == "SeedVC").sum()),
            "single_target_speaker_limitation": "LT0103 for all 666 clips (100% assigned to train)",
            "linked_commonvoice_utterances_in_40k": 170,
            "unlinked_commonvoice_utterances_in_40k": 496,
            "train_balanced_windows": int((df_train_final["generator"] == "SeedVC").sum()),
            "val_windows": int((df_val_unbal_final["generator"] == "SeedVC").sum()),
        },
        "step2_exact_dup_nv_conflict_groups": {
            "group_count": 8,
            "source_rows_preserved": int((df_src["exact_dup_conflict_flag"].astype(str).str.lower() == "true").sum()),
            "split_distribution": df_src.loc[df_src["exact_dup_conflict_flag"].astype(str).str.lower() == "true", "split"].value_counts().to_dict(),
            "cross_split_groups": 0,
        },
        "nonstandard_filename_anomalies": {
            "source_rows": anomalies_src,
            "window_rows": anomalies_win,
        },
    }
    p_miss = manifests_dir / "speechfake_step5_missing_provenance.json"
    p_miss.write_text(json.dumps(missing_prov, indent=2), encoding="utf-8")

    # 6. Reproducibility Configuration
    pkg_versions = {}
    for pkg in ("sklearn", "scipy", "numpy", "pandas", "soundfile", "torch", "torchaudio", "joblib", "yaml", "pytest"):
        mod = importlib.import_module(pkg)
        pkg_versions[pkg] = getattr(mod, "__version__", "unknown")

    repro = {
        "project": cfg["project"],
        "paths": cfg["paths"],
        "audio_standard": {
            "sample_rate": 16000,
            "channels": 1,
            "subtype": "PCM_16",
            "speechfake_window_seconds": 2.0,
            "non_overlapping": True,
            "max_windows_per_clip": 2,
            "zero_padding": False,
            "symmetric_trim_dBFS": -50.0,
            "symmetric_edge_pad_ms": 50,
            "active_rms_target_dBFS": -23.0,
            "peak_ceiling_dBFS": -1.0,
            "shortcut_mitigation_applied_to_audio": False,
            "pending_controlled_experiments": ["mp3_hf_cutoff_harmonization", "dc_offset_highpass", "cross_dataset_eval"],
        },
        "package_versions": pkg_versions,
        "authoritative_input_manifests": {
            p.name: {"rows": int(len(pd.read_csv(p, usecols=[0]))), "sha256": file_sha256(p)}
            for p in (p_s3a, p_all, p_bal, p_vu, p_vb, p_ex, p_feat, p_pred)
        },
        "frozen_step5_outputs": {
            p.name: {"bytes": p.stat().st_size, "sha256": file_sha256(p)}
            for p in (p_f_train, p_f_val_b, p_f_val_u, p_f_map)
        },
    }
    p_repro = configs_dir / "speechfake_reproducibility.json"
    p_repro.write_text(json.dumps(repro, indent=2), encoding="utf-8")

    # 7. Final Summary Report
    def dist_summary(sub_df: pd.DataFrame) -> dict:
        return {
            "total": int(len(sub_df)),
            "by_label": sub_df["label"].value_counts().to_dict(),
            "by_corpus": sub_df["corpus"].value_counts().to_dict(),
            "by_generator_type": sub_df["generator_type"].value_counts().to_dict(),
            "by_duration_bin": sub_df["duration_bin"].value_counts().to_dict() if "duration_bin" in sub_df.columns else {},
            "by_stream": {
                f"{k[0]}|{k[1]}|{k[2]}": int(v)
                for k, v in sub_df.groupby(["label", "generator_type", "generator"]).size().items()
            },
        }

    step5_disk_bytes = sum(p.stat().st_size for p in (p_f_train, p_f_val_b, p_f_val_u, p_f_map))
    tier2_clarification = build_tier2_clarification(df_feat, rep4)

    final_report = {
        "stage": "Overall Stage 4 — SpeechFake Step 5: Final Grouping, Leakage Audit and Split Freeze",
        "status": "complete_speechfake_phase_a_frozen_stop_here",
        "seed": seed,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "tier2_metadata_clarification": tier2_clarification,
        "final_counts_summary": {
            "source_clips_frozen": int(len(df_map)),
            "all_valid_windows_Step3B": int(len(df_all)),
            "excluded_entries_Step3B": int(len(df_ex)),
            "final_train_balanced": dist_summary(df_train_final),
            "final_val_balanced": dist_summary(df_val_bal_final),
            "final_val_unbalanced": dist_summary(df_val_unbal_final),
        },
        "source_duration_and_selection_bias_summary": {
            "excluded_reasons": df_ex["exclusion_reason"].value_counts().to_dict(),
            "excluded_by_label": df_ex["label"].value_counts().to_dict(),
            "lowest_survival_generators": sorted(rep4["selection_bias_2s_by_generator"], key=lambda x: x["survival_pct"])[:6],
            "highest_survival_generators": sorted(rep4["selection_bias_2s_by_generator"], key=lambda x: x["survival_pct"])[-6:],
        },
        "stage3_shortcut_audit_summary": {
            "primary_tier1_random_forest_val_balanced_roc_auc": rep4["tier1_acoustic_summary_baseline"]["models"]["random_forest"]["val_balanced_11536"]["roc_auc"],
            "fireredtts_val_roc_auc": rep4["tier1_acoustic_summary_baseline"]["models"]["random_forest"]["val_unbalanced_fireredtts_vs_real"]["roc_auc"],
            "fireredtts_val_recall": rep4["tier1_acoustic_summary_baseline"]["models"]["random_forest"]["val_unbalanced_fireredtts_vs_real"]["recall"],
            "non_fireredtts_val_roc_auc": rep4["tier1_acoustic_summary_baseline"]["models"]["random_forest"]["val_unbalanced_non_fireredtts_vs_real"]["roc_auc"],
            "key_shortcut_drivers": rep4["univariate_feature_ranking_top20"][:8],
            "mitigation_audio_changes_applied": False,
        },
        "leakage_audit_ref": str(p_leak),
        "missing_provenance_ref": str(p_miss),
        "reproducibility_config_ref": str(p_repro),
        "disk_usage": {
            "new_step5_csvs_bytes": step5_disk_bytes,
            "new_step5_csvs_mb": round(step5_disk_bytes / (1024 * 1024), 2),
            "existing_step3b_windows_gb": 3.188,
            "audio_files_modified": 0,
        },
        "outputs": {
            "final_train_manifest_csv": str(p_f_train),
            "final_val_balanced_manifest_csv": str(p_f_val_b),
            "final_val_unbalanced_manifest_csv": str(p_f_val_u),
            "source_to_window_map_csv": str(p_f_map),
            "final_report_json": str(manifests_dir / "speechfake_step5_final_report.json"),
            "leakage_audit_json": str(p_leak),
            "missing_provenance_json": str(p_miss),
            "reproducibility_json": str(p_repro),
            "log_path": str(log_path),
        },
    }
    p_final_rep = manifests_dir / "speechfake_step5_final_report.json"
    p_final_rep.write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    logger.info(
        f"Overall Stage 4 / Step 5 complete in {final_report['runtime_seconds']}s | "
        f"train={len(df_train_final):,}, val_bal={len(df_val_bal_final):,}, val_unbal={len(df_val_unbal_final):,}, "
        f"map={len(df_map):,} | leakage={leakage_audit['overall_status']}"
    )


if __name__ == "__main__":
    main()
