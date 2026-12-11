"""Stage 3 verification tests for SpeechFake 40k selection, manifest, overlap, and shortcut reports."""

from pathlib import Path
import json
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path


def test_speechfake_40k_manifest_and_reports() -> None:
    selected_path = PROJECT_ROOT / "manifests" / "speechfake_selected_ids.csv"
    manifest_path = PROJECT_ROOT / "manifests" / "speechfake_manifest.csv"
    overlap_path = PROJECT_ROOT / "manifests" / "speechfake_speaker_overlap.csv"
    audit_path = PROJECT_ROOT / "manifests" / "speechfake_audit_report.json"
    pool_path = PROJECT_ROOT / "manifests" / "speechfake_candidate_pool_audit.json"
    shortcut_path = PROJECT_ROOT / "manifests" / "speechfake_shortcut_report.json"

    for p in (selected_path, manifest_path, overlap_path, audit_path, pool_path, shortcut_path):
        assert p.exists(), f"Missing {p}"

    df = pd.read_csv(manifest_path, keep_default_na=False)
    assert len(df) == 40000
    assert (df["label"] == "real").sum() == 20000
    assert (df["label"] == "fake").sum() == 20000
    assert set(df["language"].unique()) == {"en"}
    assert (df["split"] == "").all()

    cv = df[df["corpus"] == "CommonVoice"]
    assert len(cv) == 14000
    assert (cv["speaker_id"] == "unavailable").all()
    assert (cv["speaker_id_type"] == "unavailable").all()

    overlap = pd.read_csv(overlap_path)
    assert len(overlap) == 218
    assert (overlap["appears_in_both_real_and_fake"]).all()

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["rows_dropped"] == 0
    assert audit["manifest_total_rows"] == 40000
    assert len(audit["generator_stream_counts"]) == 31  # 30 BD streams + none|none

    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    assert pool["fake_md_edgetts_count"] == 20000
    assert any("TTS_MeloTTS_en.csv" in e["csv"] for e in pool["excluded_csvs"])

    shortcut = json.loads(shortcut_path.read_text(encoding="utf-8"))
    assert shortcut["manifest_rows"] == 40000
    assert shortcut["waveform_shortcut_summary"]["scanned_clips"] == 4000


def test_speechfake_step1_qc_invariants() -> None:
    step1_manifest = PROJECT_ROOT / "manifests" / "speechfake_step1_manifest.csv"
    step1_dropped = PROJECT_ROOT / "manifests" / "speechfake_step1_dropped.csv"
    step1_report = PROJECT_ROOT / "manifests" / "speechfake_step1_report.json"
    for p in (step1_manifest, step1_dropped, step1_report):
        assert p.exists(), f"Missing {p}"

    df = pd.read_csv(step1_manifest, keep_default_na=False)
    assert len(df) == 40000
    assert (df["label"] == "real").sum() == 20000
    assert (df["label"] == "fake").sum() == 20000
    assert df["csv_rel_path"].nunique() == 40000
    assert (df["post_trim_duration_50dB"] >= 1.0).all()
    assert (df["processed_peak_amp"] <= 0.8913).all()
    assert (df["split"] == "").all()

    rep = json.loads(step1_report.read_text(encoding="utf-8"))
    assert rep["before_counts"]["total"] == 40000
    assert rep["dropped_counts"]["total"] == 1116
    assert rep["refill_counts"]["total_refilled"] == 1116
    assert rep["after_counts"]["total"] == 40000


def test_speechfake_step2_dedup_invariants() -> None:
    s1 = pd.read_csv(PROJECT_ROOT / "manifests" / "speechfake_step1_manifest.csv", keep_default_na=False)
    s2_path = PROJECT_ROOT / "manifests" / "speechfake_step2_manifest.csv"
    ex_path = PROJECT_ROOT / "manifests" / "speechfake_step2_excluded_duplicates.csv"
    nd_path = PROJECT_ROOT / "manifests" / "speechfake_step2_near_duplicates.csv"
    ex_rep_path = PROJECT_ROOT / "manifests" / "speechfake_step2_exact_duplicates_report.json"
    nd_rep_path = PROJECT_ROOT / "manifests" / "speechfake_step2_near_duplicates_report.json"
    for p in (s2_path, ex_path, nd_path, ex_rep_path, nd_rep_path):
        assert p.exists(), f"Missing {p}"

    s2 = pd.read_csv(s2_path, keep_default_na=False)
    ex = pd.read_csv(ex_path, keep_default_na=False)
    assert len(s1) == 40000
    assert len(s2) + len(ex) == len(s1)
    assert len(set(s2["csv_rel_path"]) & set(ex["csv_rel_path"])) == 0
    assert (s2["split"] == "").all()

    pcm_counts = s2["pcm_sha256"].value_counts()
    rem_dups = pcm_counts[pcm_counts > 1].index
    assert len(rem_dups) == 8
    assert s2[s2["pcm_sha256"].isin(rem_dups)]["exact_dup_conflict_flag"].all()

    ex_rep = json.loads(ex_rep_path.read_text(encoding="utf-8"))
    assert ex_rep["conflict_groups_flagged_for_manual_review"] == 8
    assert ex_rep["excluded_exact_duplicate_rows"] == 64

    nd_rep = json.loads(nd_rep_path.read_text(encoding="utf-8"))
    assert nd_rep["cross_label_real_fake_groups_preserved"] == 1539


def test_speechfake_step2_v2_refill_invariants() -> None:
    v2_path = PROJECT_ROOT / "manifests" / "speechfake_step2_v2_manifest.csv"
    v2_rep_path = PROJECT_ROOT / "manifests" / "speechfake_step2_v2_refill_report.json"
    ex_path = PROJECT_ROOT / "manifests" / "speechfake_step2_excluded_duplicates.csv"
    s1_drop_path = PROJECT_ROOT / "manifests" / "speechfake_step1_dropped.csv"
    for p in (v2_path, v2_rep_path, ex_path, s1_drop_path):
        assert p.exists(), f"Missing {p}"

    v2 = pd.read_csv(v2_path, keep_default_na=False)
    ex = pd.read_csv(ex_path, keep_default_na=False)
    s1d = pd.read_csv(s1_drop_path, keep_default_na=False)

    assert len(v2) == 40000
    assert (v2["label"] == "real").sum() == 20000
    assert (v2["label"] == "fake").sum() == 20000
    assert v2["csv_rel_path"].nunique() == 40000
    assert (v2["split"] == "").all()
    assert len(set(v2["csv_rel_path"]) & set(ex["csv_rel_path"])) == 0
    assert len(set(v2["csv_rel_path"]) & set(s1d["csv_rel_path"])) == 0

    pcm_counts = v2["pcm_sha256"].value_counts()
    rem_dups = pcm_counts[pcm_counts > 1].index
    assert len(rem_dups) == 8
    assert v2[v2["pcm_sha256"].isin(rem_dups)]["exact_dup_conflict_flag"].all()

    rep = json.loads(v2_rep_path.read_text(encoding="utf-8"))
    assert rep["v2_total_rows"] == 40000
    assert rep["stream_quota_mismatches_vs_original"] == {}


def test_speechfake_stage3_overlap_audit_invariants() -> None:
    dur_path = PROJECT_ROOT / "manifests" / "speechfake_duration_analysis_report.json"
    rep_path = PROJECT_ROOT / "manifests" / "speechfake_stage3_overlap_report.json"
    ov_path = PROJECT_ROOT / "manifests" / "speechfake_stage3_overlap_manifest.csv"
    spk_path = PROJECT_ROOT / "manifests" / "speechfake_stage3_speaker_overlap.csv"
    utt_path = PROJECT_ROOT / "manifests" / "speechfake_stage3_utterance_overlap.csv"
    cross_path = PROJECT_ROOT / "manifests" / "speechfake_stage3_cross_generator_overlap.csv"
    uflag_path = PROJECT_ROOT / "manifests" / "speechfake_stage3_uncertainty_flags.csv"
    for p in (dur_path, rep_path, ov_path, spk_path, utt_path, cross_path, uflag_path):
        assert p.exists(), f"Missing {p}"

    df = pd.read_csv(ov_path, keep_default_na=False)
    assert len(df) == 40000
    assert (df["label"] == "real").sum() == 20000
    assert (df["label"] == "fake").sum() == 20000
    assert (df["split"] == "").all()

    cv = df[df["corpus"] == "CommonVoice"]
    assert len(cv) == 14000
    assert (cv["acoustic_target_speaker_id"] == "unavailable").all()

    tts = df[df["generator_type"] == "TTS"]
    assert len(tts) == 10002
    assert (tts["acoustic_target_speaker_type"] == "synthetic_preset").all()
    assert (tts["acoustic_source_speaker_id"] == "none").all()

    svc = df[df["generator"] == "SeedVC"]
    assert len(svc) == 666
    assert (svc["acoustic_target_speaker_id"] == "LT0103").all()
    assert (svc["acoustic_source_speaker_id"] == "unavailable").all()
    assert svc["true_canonical_utterance_id"].str.startswith("common_voice_en_").all()

    sg = df[df["generator"] == "StarGAN"]
    assert len(sg) == 666
    assert (sg["acoustic_source_speaker_type"] == "genuine_human").all()
    assert (sg["acoustic_target_speaker_type"] == "genuine_human").all()

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["speaker_overlap_across_real_and_fake"]["real_and_recorded_fake_speaker_id_only"] == 204
    assert rep["speaker_overlap_across_real_and_fake"]["real_and_any_fake_acoustic_human_speaker"] == 341
    assert rep["seedvc_source_and_target_audit"]["seedvc_source_utterances_also_in_real_commonvoice_40k"] == 170
    assert rep["canonical_utterance_and_step2_ndg_reconciliation"]["stage3_true_canonical_multi_member_groups"] == 3995
    assert rep["canonical_utterance_and_step2_ndg_reconciliation"]["stage3_utterance_groups_missed_by_step2_ndg"] == 686


def test_speechfake_stage3_reconciliation_invariants() -> None:
    rec_path = PROJECT_ROOT / "manifests" / "speechfake_stage3_reconciliation_report.json"
    assert rec_path.exists(), f"Missing {rec_path}"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))

    pf = rec["preserved_files_verified"]
    assert pf["step2_v2_manifest_rows"] == 40000
    assert pf["stage3_overlap_manifest_rows"] == 40000
    assert pf["exact_row_alignment"] is True
    assert pf["duplicate_csv_rel_path_count"] == 0

    i1 = rec["issue_1_real_fake_speaker_overlap"]
    assert i1["unique_speaker_counts"]["union_unique_real_fake_acoustic_human"] == 341
    assert i1["pairwise_and_triple_intersections"]["inclusion_exclusion_check"] == 341
    assert i1["mutually_exclusive_partition_of_341"]["sum_check"] == 341

    i2 = rec["issue_2_genuine_human_population"]["reconciled_totals"]
    assert (
        i2["fake_nv"]
        + i2["fake_vc_zero_shot_5_streams"]
        + i2["fake_vc_stargan"]
        + i2["fake_vc_seedvc_target_known_source_unavailable"]
        == 9998
    )
    assert i2["fake_total"] == 20000 and i2["real_total"] == 20000 and i2["grand_total_reconciled"] == 40000

    i3 = rec["issue_3_cross_generator_stream_pairs"]
    assert i3["reconciled_sum_475"] == 475
    assert len(i3["missing_15_speaker_only_pairs"]) == 15
    assert i3["mutually_exclusive_3x3_matrix"]["REAL-FAKE"]["subtotal"] == 59
    assert i3["mutually_exclusive_3x3_matrix"]["FAKE-FAKE"]["subtotal"] == 416

    i4 = rec["issue_4_canonical_utterance_reconciliation"]
    ev = i4["exact_evolution_from_3312_to_3995"]
    assert ev["step2_multi_ids_reconciled_check"] == 3312
    assert ev["stage3_true_canonical_groups_reconciled_check"] == 3995
    assert ev["step2_ndg_count_zero_groups"] == 686
    assert ev["invalid_merges_verified_zero"] == 0
    assert i4["vc_target_ref_audit"]["total_pair_edges_1455"] == 1455

    i5 = rec["issue_5_separate_relationship_graphs"]["separate_graphs"]
    assert i5["graph_1_canonical_source_utterance"]["largest_component_size"] == 5
    assert i5["graph_2_acoustic_human_speaker_single_source_real_nv"]["largest_component_size"] == 106
    assert i5["graph_3_vc_source_speaker_identity"]["largest_component_size"] == 49
    assert i5["graph_4_vc_target_speaker_identity"]["largest_component_size"] == 864
    assert i5["graph_5_tts_text_origin_speaker_not_acoustic"]["largest_component_size"] == 77


def test_speechfake_step3a_split_invariants() -> None:
    s3a_path = PROJECT_ROOT / "manifests" / "speechfake_step3a_split_manifest.csv"
    s3a_rep_path = PROJECT_ROOT / "manifests" / "speechfake_step3a_split_report.json"
    v2_path = PROJECT_ROOT / "manifests" / "speechfake_step2_v2_manifest.csv"
    for p in (s3a_path, s3a_rep_path, v2_path):
        assert p.exists(), f"Missing {p}"

    df = pd.read_csv(s3a_path, keep_default_na=False)
    v2 = pd.read_csv(v2_path, keep_default_na=False)
    assert len(df) == 40000
    assert (v2["split"] == "").all()
    assert set(df["split"].unique()) == {"train", "val"}

    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    assert len(tr) == 27476 and (tr["label"] == "real").sum() == 13738 and (tr["label"] == "fake").sum() == 13738
    assert len(va) == 12524 and (va["label"] == "real").sum() == 6262 and (va["label"] == "fake").sum() == 6262

    assert (tr["generator"] == "FireRedTTS").sum() == 0
    assert (va["generator"] == "FireRedTTS").sum() == 667
    assert (tr["generator"] == "SeedVC").sum() == 666
    assert (va["generator"] == "SeedVC").sum() == 0

    ignore = {"", "unavailable", "none", "singleton", "1", "tmp_cn"}
    for col in (
        "split_group_id",
        "source_clip_id",
        "true_canonical_utterance_id",
        "exact_dup_group_id",
        "near_duplicate_group_id",
        "real_nv_speaker_id",
        "vc_source_speaker_id",
    ):
        s_tr = set(tr[col]) - ignore
        s_va = set(va[col]) - ignore
        assert len(s_tr & s_va) == 0, f"Cross-split leakage in {col}: {list(s_tr & s_va)[:5]}"

    rep = json.loads(s3a_rep_path.read_text(encoding="utf-8"))
    assert rep["atomic_groups_summary"]["total_atomic_groups"] == 21934
    assert rep["atomic_groups_summary"]["component_size_distribution"]["max_size"] == 168
    assert all(v["passed"] for v in rep["leakage_checks"].values())


def test_speechfake_step3b_windowing_invariants() -> None:
    import soundfile as sf

    all_p = PROJECT_ROOT / "manifests" / "speechfake_step3b_all_windows_manifest.csv"
    bal_p = PROJECT_ROOT / "manifests" / "speechfake_step3b_balanced_manifest.csv"
    vu_p = PROJECT_ROOT / "manifests" / "speechfake_step3b_val_unbalanced_manifest.csv"
    vb_p = PROJECT_ROOT / "manifests" / "speechfake_step3b_val_balanced_manifest.csv"
    ex_p = PROJECT_ROOT / "manifests" / "speechfake_step3b_excluded_short.csv"
    rep_p = PROJECT_ROOT / "manifests" / "speechfake_step3b_windowing_report.json"
    for p in (all_p, bal_p, vu_p, vb_p, ex_p, rep_p):
        assert p.exists(), f"Missing {p}"

    all_w = pd.read_csv(all_p, keep_default_na=False)
    bal_w = pd.read_csv(bal_p, keep_default_na=False)
    val_u = pd.read_csv(vu_p, keep_default_na=False)
    val_b = pd.read_csv(vb_p, keep_default_na=False)

    assert len(all_w) == 53450
    assert (all_w["window_duration_sec"].astype(float) == 2.0).all()
    assert set(all_w["window_index"].astype(int).unique()) <= {0, 1}
    assert (all_w["windows_from_source"].astype(int) <= 2).all()

    assert len(bal_w) == 35962
    assert len(val_u) == 16474
    assert len(val_b) == 11536
    assert (bal_w[bal_w["split"] == "train"]["label"] == "real").sum() == 12213
    assert (bal_w[bal_w["split"] == "train"]["label"] == "fake").sum() == 12213
    assert (val_b["label"] == "real").sum() == 5768
    assert (val_b["label"] == "fake").sum() == 5768

    # Duration-bin balancing exact inside both splits
    for sp in ("train", "val"):
        sub = bal_w[bal_w["split"] == sp]
        ct = pd.crosstab(sub["duration_bin"], sub["label"])
        assert (ct["real"] == ct["fake"]).all()

    # Window-level cross-split leakage check
    tr = all_w[all_w["split"] == "train"]
    va = all_w[all_w["split"] == "val"]
    assert (tr["generator"] == "FireRedTTS").sum() == 0
    assert (va["generator"] == "SeedVC").sum() == 0
    ignore = {"", "unavailable", "none", "singleton", "1", "tmp_cn"}
    for col in ("split_group_id", "source_clip_id", "true_canonical_utterance_id", "real_nv_speaker_id", "vc_source_speaker_id"):
        assert len((set(tr[col]) - ignore) & (set(va[col]) - ignore)) == 0

    # Sample-verify generated WAV headers (full 53,450 check passed in task-709)
    for wp in list(all_w["window_path"].head(25)) + list(all_w["window_path"].tail(25)):
        info = sf.info(wp)
        assert info.samplerate == 16000 and info.channels == 1 and info.frames == 32000 and info.subtype == "PCM_16"

    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["disk_usage"]["wav_files_written"] == 53450


def test_speechfake_step4_shortcut_audit_invariants() -> None:
    from sklearn.metrics import roc_auc_score

    feat_p = PROJECT_ROOT / "manifests" / "speechfake_step4_shortcut_features.csv"
    pred_p = PROJECT_ROOT / "manifests" / "speechfake_step4_predictions.csv"
    rep_p = PROJECT_ROOT / "manifests" / "speechfake_step4_shortcut_report.json"
    all_p = PROJECT_ROOT / "manifests" / "speechfake_step3b_all_windows_manifest.csv"
    for p in (feat_p, pred_p, rep_p, all_p):
        assert p.exists(), f"Missing {p}"

    feat = pd.read_csv(feat_p, keep_default_na=False)
    preds = pd.read_csv(pred_p, keep_default_na=False)
    all_w = pd.read_csv(all_p, usecols=["window_id", "split", "split_group_id", "label"], keep_default_na=False)
    rep = json.loads(rep_p.read_text(encoding="utf-8"))

    assert len(feat) == 53450
    assert (feat["window_id"] == all_w["window_id"]).all()
    assert (feat["split"] == all_w["split"]).all()
    assert (feat["split_group_id"] == all_w["split_group_id"]).all()
    assert int(feat.isna().sum().sum()) == 0

    assert len(preds) == 40900
    tr_p = preds[preds["split"] == "train"]
    va_p = preds[preds["split"] == "val"]
    va_b = va_p[va_p["selected_in_balanced_bool"].astype(str).str.lower() == "true"]
    assert len(tr_p) == 24426 and len(va_p) == 16474 and len(va_b) == 11536

    y_tr = (tr_p["label"] == "fake").astype(int).to_numpy()
    y_vu = (va_p["label"] == "fake").astype(int).to_numpy()
    y_vb = (va_b["label"] == "fake").astype(int).to_numpy()

    forbidden = {"label", "y", "corpus", "generator", "generator_type", "window_path", "source_clip_id", "split", "split_group_id"}
    for suite_key, suite_rep in (
        ("tier1_acoustic_summary", rep["tier1_acoustic_summary_baseline"]),
        ("tier2_acoustic_plus_pipeline", rep["tier2_acoustic_plus_pipeline_baseline"]),
    ):
        assert not (set(suite_rep["features"]) & forbidden)
        for m_name, m_rep in suite_rep["models"].items():
            col = f"{suite_key}__{m_name}_prob"
            assert round(float(roc_auc_score(y_tr, tr_p[col])), 5) == m_rep["train_groupkfold_5_oof"]["roc_auc"]
            assert round(float(roc_auc_score(y_vb, va_b[col])), 5) == m_rep["val_balanced_11536"]["roc_auc"]
            assert round(float(roc_auc_score(y_vu, va_p[col])), 5) == m_rep["val_unbalanced_16474"]["roc_auc"]

    assert rep["audit_guarantees"]["audio_modified"] is False
    assert rep["audit_guarantees"]["splits_modified"] is False
    assert rep["audit_guarantees"]["group_kfold_column"] == "split_group_id"

    # Verify balanced val subset of unbalanced val and FireRedTTS RF val metrics from predictions
    from sklearn.metrics import recall_score

    assert set(va_b["window_id"]).issubset(set(va_p["window_id"]))
    fr_real = va_p[(va_p["generator"] == "FireRedTTS") | (va_p["label"] == "real")]
    y_fr = (fr_real["label"] == "fake").astype(int).to_numpy()
    p_fr = fr_real["tier1_acoustic_summary__random_forest_prob"].to_numpy()
    assert round(float(roc_auc_score(y_fr, p_fr)), 5) == 0.57114
    assert round(float(recall_score(y_fr, (p_fr >= 0.5).astype(int))), 5) == 0.13221


def test_speechfake_step5_final_freeze_and_leakage_invariants() -> None:
    tr_p = PROJECT_ROOT / "manifests" / "speechfake_step5_train_manifest.csv"
    vb_p = PROJECT_ROOT / "manifests" / "speechfake_step5_val_balanced_manifest.csv"
    vu_p = PROJECT_ROOT / "manifests" / "speechfake_step5_val_unbalanced_manifest.csv"
    mp_p = PROJECT_ROOT / "manifests" / "speechfake_step5_source_to_window_map.csv"
    rep_p = PROJECT_ROOT / "manifests" / "speechfake_step5_final_report.json"
    lk_p = PROJECT_ROOT / "manifests" / "speechfake_step5_leakage_audit.json"
    ms_p = PROJECT_ROOT / "manifests" / "speechfake_step5_missing_provenance.json"
    rp_p = PROJECT_ROOT / "configs" / "speechfake_reproducibility.json"
    for p in (tr_p, vb_p, vu_p, mp_p, rep_p, lk_p, ms_p, rp_p):
        assert p.exists(), f"Missing {p}"

    tr = pd.read_csv(tr_p, keep_default_na=False)
    vb = pd.read_csv(vb_p, keep_default_na=False)
    vu = pd.read_csv(vu_p, keep_default_na=False)
    mp = pd.read_csv(mp_p, keep_default_na=False)
    lk = json.loads(lk_p.read_text(encoding="utf-8"))
    frep = json.loads(rep_p.read_text(encoding="utf-8"))

    assert len(tr) == 24426 and (tr["label"] == "real").sum() == 12213 and (tr["label"] == "fake").sum() == 12213
    assert len(vb) == 11536 and (vb["label"] == "real").sum() == 5768 and (vb["label"] == "fake").sum() == 5768
    assert len(vu) == 16474 and (vu["label"] == "real").sum() == 9574 and (vu["label"] == "fake").sum() == 6900
    assert len(mp) == 40000
    assert int(mp["extracted_window_count"].sum()) == 53450
    assert int(mp["balanced_window_count"].sum()) == 35962
    assert int(mp["excluded_entry_count"].sum()) == 6349
    assert (mp["mapping_status"] == "unaccounted").sum() == 0

    assert set(vb["window_id"]).issubset(set(vu["window_id"]))
    assert (tr["generator"] == "FireRedTTS").sum() == 0
    assert (vb["generator"] == "FireRedTTS").sum() == 841
    assert (vu["generator"] == "FireRedTTS").sum() == 953
    assert (tr["generator"] == "SeedVC").sum() == 1099
    assert (vu["generator"] == "SeedVC").sum() == 0

    ignore = {"", "unavailable", "none", "singleton", "1", "tmp_cn"}
    for col in (
        "split_group_id",
        "source_clip_id",
        "true_canonical_utterance_id",
        "exact_dup_group_id",
        "near_duplicate_group_id",
        "real_nv_speaker_id",
        "vc_source_speaker_id",
    ):
        assert len((set(tr[col]) - ignore) & (set(vu[col]) - ignore)) == 0, f"Step 5 cross-split leak in {col}"

    assert lk["overall_status"] == "PASS"
    assert all(c["status"] == "PASS" for c in lk["checks"].values())
    assert len(frep["tier2_metadata_clarification"]["fields"]) == 6
    assert frep["stage3_shortcut_audit_summary"]["mitigation_audio_changes_applied"] is False
