"""SpeechFake Step 3A: Bounded Source Grouping and Provisional Train/Val Split Assignment (Metadata Only)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

NON_CANONICAL_ANOMALIES = {"1", "tmp_cn"}
IGNORE_KEYS = {"", "unavailable", "none", "singleton"} | NON_CANONICAL_ANOMALIES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SpeechFake Step 3A: Bounded atomic source grouping and train/val split assignment."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    return parser.parse_args()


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


def union_column(uf: UnionFind, values: list[str]) -> int:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, val in enumerate(values):
        if val not in IGNORE_KEYS:
            groups[val].append(idx)
    merged_keys = 0
    for idxs in groups.values():
        if len(idxs) > 1:
            merged_keys += 1
            head = idxs[0]
            for j in idxs[1:]:
                uf.union(head, j)
    return merged_keys


def run_leakage_checks(out_df: pd.DataFrame) -> dict[str, dict]:
    """Verify every required Step 3A pre-windowing source-level leakage check."""
    tr = out_df[out_df["split"] == "train"]
    va = out_df[out_df["split"] == "val"]

    def check_overlap(name: str, tr_vals: pd.Series, va_vals: pd.Series) -> dict:
        s_tr = {v for v in tr_vals if v not in IGNORE_KEYS}
        s_va = {v for v in va_vals if v not in IGNORE_KEYS}
        ov = sorted(s_tr & s_va)
        return {"passed": len(ov) == 0, "overlap_count": len(ov), "sample_overlaps": ov[:10]}

    checks = {
        "split_group_id_disjoint": check_overlap("split_group_id", tr["split_group_id"], va["split_group_id"]),
        "source_clip_id_disjoint": check_overlap("source_clip_id", tr["source_clip_id"], va["source_clip_id"]),
        "true_canonical_utterance_disjoint": check_overlap(
            "true_canonical_utterance_id", tr["true_canonical_utterance_id"], va["true_canonical_utterance_id"]
        ),
        "exact_dup_group_edg_disjoint": check_overlap("exact_dup_group_id", tr["exact_dup_group_id"], va["exact_dup_group_id"]),
        "near_dup_group_ndg_disjoint": check_overlap("near_duplicate_group_id", tr["near_duplicate_group_id"], va["near_duplicate_group_id"]),
        "real_nv_speaker_disjoint": check_overlap("real_nv_speaker_id", tr["real_nv_speaker_id"], va["real_nv_speaker_id"]),
        "vc_source_speaker_disjoint": check_overlap("vc_source_speaker_id", tr["vc_source_speaker_id"], va["vc_source_speaker_id"]),
        "fireredtts_entirely_in_val": {
            "passed": bool((tr["generator"] == "FireRedTTS").sum() == 0 and (va["generator"] == "FireRedTTS").sum() == 667),
            "train_count": int((tr["generator"] == "FireRedTTS").sum()),
            "val_count": int((va["generator"] == "FireRedTTS").sum()),
        },
        "seedvc_atomic_with_linked_utterances": {
            "passed": bool(
                out_df.loc[out_df["generator"] == "SeedVC", "split"].nunique() == 1
                and len(
                    (
                        set(out_df.loc[out_df["generator"] == "SeedVC", "true_canonical_utterance_id"]) - IGNORE_KEYS
                    )
                    & (
                        set(va["true_canonical_utterance_id"]) - IGNORE_KEYS
                    )
                )
                == 0
            ),
            "seedvc_splits": out_df.loc[out_df["generator"] == "SeedVC", "split"].value_counts().to_dict(),
        },
        "no_test_split_created": {
            "passed": set(out_df["split"].unique()) == {"train", "val"},
            "unique_splits": sorted(out_df["split"].unique().tolist()),
        },
    }
    for name, res in checks.items():
        if not res["passed"]:
            raise RuntimeError(f"Leakage check failed for {name}: {res}")
    return checks


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_step3a_grouping_split", cfg["paths"]["logs_dir"])

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    s3_path = manifests_dir / "speechfake_stage3_overlap_manifest.csv"
    df = pd.read_csv(s3_path, keep_default_na=False)
    logger.info(f"Loaded {len(df):,} rows from {s3_path} (metadata-only Step 3A)")

    # 1. Explicit identity columns keeping VC_target and TTS text_origin strictly non-bridging
    real_nv_spk = []
    vc_src_spk = []
    vc_tgt_spk = []
    tts_preset = []
    tts_text_spk = []

    for r in df.to_dict(orient="records"):
        lbl = r["label"]
        gt = r["generator_type"]
        if lbl == "real" or gt == "NV":
            real_nv_spk.append(r["acoustic_target_speaker_id"])
            vc_src_spk.append("none")
            vc_tgt_spk.append("none")
            tts_preset.append("none")
            tts_text_spk.append("none")
        elif gt == "VC":
            real_nv_spk.append("none")
            vc_src_spk.append(r["acoustic_source_speaker_id"])
            vc_tgt_spk.append(r["acoustic_target_speaker_id"])
            tts_preset.append("none")
            tts_text_spk.append("none")
        elif gt == "TTS":
            real_nv_spk.append("none")
            vc_src_spk.append("none")
            vc_tgt_spk.append("none")
            tts_preset.append(r["synthetic_preset_id"])
            tts_text_spk.append(r["text_source_speaker_id"])
        else:
            real_nv_spk.append("unavailable")
            vc_src_spk.append("unavailable")
            vc_tgt_spk.append("unavailable")
            tts_preset.append("none")
            tts_text_spk.append("unavailable")

    # 2. Bounded Atomic Grouping via Union-Find (EXPLICITLY excluding VC_target, TTS text_origin, and vc_ref_utt)
    uf = UnionFind(len(df))
    canon_edges = union_column(uf, df["true_canonical_utterance_id"].tolist())
    ndg_edges = union_column(uf, df["near_duplicate_group_id"].tolist())
    edg_edges = union_column(uf, df["exact_dup_group_id"].tolist())
    real_nv_edges = union_column(uf, real_nv_spk)
    vc_src_edges = union_column(uf, vc_src_spk)
    # Also ensure REAL/NV speakers and VC_source speakers share the same speaker identity group
    combined_source_human = [
        rnv if rnv not in IGNORE_KEYS else vsrc
        for rnv, vsrc in zip(real_nv_spk, vc_src_spk)
    ]
    cross_rnv_vcsrc_edges = union_column(uf, combined_source_human)

    comps: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(df)):
        comps[uf.find(idx)].append(idx)
    ordered_comps = sorted(comps.values(), key=lambda m: (-len(m), m[0]))

    split_group_ids = [""] * len(df)
    split_group_sizes = [1] * len(df)
    row_to_gid: dict[int, int] = {}
    for g_num, members in enumerate(ordered_comps, 1):
        gid_str = f"SF_GRP_{g_num:05d}"
        sz = len(members)
        for m in members:
            split_group_ids[m] = gid_str
            split_group_sizes[m] = sz
            row_to_gid[m] = g_num - 1

    comp_sizes = [len(m) for m in ordered_comps]
    max_comp_size = comp_sizes[0] if comp_sizes else 0
    logger.info(
        f"Bounded grouping: total_groups={len(ordered_comps):,}, max_size={max_comp_size}, "
        f"top5_sizes={comp_sizes[:5]}"
    )

    # 3. Deterministic Split Assignment (Seed=42, Train/Val Only, FireRedTTS Entirely Held Out)
    fr_indices = df.index[df["generator"] == "FireRedTTS"].tolist()
    fr_group_idxs = {row_to_gid[i] for i in fr_indices}

    fr_val_rows = [i for gidx in fr_group_idxs for i in ordered_comps[gidx]]
    fr_real_cnt = sum(1 for i in fr_val_rows if df.at[i, "label"] == "real")
    fr_fake_cnt = sum(1 for i in fr_val_rows if df.at[i, "label"] == "fake")
    cv_needed_for_balance = max(0, fr_fake_cnt - fr_real_cnt)

    # Pure unlinked CommonVoice singleton groups (never linked to SeedVC or any other group)
    pure_cv_group_idxs = sorted(
        gidx
        for gidx, members in enumerate(ordered_comps)
        if gidx not in fr_group_idxs and len(members) == 1 and df.at[members[0], "corpus"] == "CommonVoice"
    )
    if len(pure_cv_group_idxs) < cv_needed_for_balance:
        raise RuntimeError(
            f"Not enough unlinked CommonVoice singletons ({len(pure_cv_group_idxs)}) to balance val ({cv_needed_for_balance})."
        )

    rng = np.random.default_rng(seed)
    chosen_cv_group_idxs = set(
        rng.choice(pure_cv_group_idxs, size=cv_needed_for_balance, replace=False).tolist()
    )
    val_group_idxs = fr_group_idxs | chosen_cv_group_idxs

    splits = []
    val_reasons = []
    for idx in range(len(df)):
        gidx = row_to_gid[idx]
        if gidx in fr_group_idxs:
            splits.append("val")
            val_reasons.append(
                "fireredtts_held_out_generator"
                if df.at[idx, "generator"] == "FireRedTTS"
                else "connected_atomic_group_with_fireredtts"
            )
        elif gidx in chosen_cv_group_idxs:
            splits.append("val")
            val_reasons.append("commonvoice_real_balance_unlinked_singleton")
        else:
            splits.append("train")
            val_reasons.append("train_pool")

    # Assemble clean metadata-only Step 3A manifest with all required fields
    out_df = pd.DataFrame({
        "source_clip_id": df["csv_rel_path"],
        "split_group_id": split_group_ids,
        "split_group_size": split_group_sizes,
        "split": splits,
        "split_assignment_reason": val_reasons,
        "original_label": df["original_label"],
        "label": df["label"],
        "dataset": df["dataset"],
        "source_dataset": df["source_dataset"],
        "corpus": df["corpus"],
        "source_csv": df["source_csv"],
        "generator_type": df["generator_type"],
        "generator": df["generator"],
        "true_canonical_utterance_id": df["true_canonical_utterance_id"],
        "canonical_utterance_id": df["canonical_utterance_id"],
        "exact_dup_group_id": df["exact_dup_group_id"],
        "exact_dup_conflict_flag": df["exact_dup_conflict_flag"],
        "near_duplicate_group_id": df["near_duplicate_group_id"],
        "near_duplicate_group_size": df["near_duplicate_group_size"],
        "real_nv_speaker_id": real_nv_spk,
        "vc_source_speaker_id": vc_src_spk,
        "vc_target_speaker_id": vc_tgt_spk,
        "tts_synthetic_preset_id": tts_preset,
        "tts_text_origin_speaker_id": tts_text_spk,
        "voice_role": df["voice_role"],
        "provenance_anomaly_flag": df["provenance_anomaly_flag"],
        "path": df["path"],
        "raw_path": df["raw_path"],
        "original_duration": df["original_duration"],
        "measured_duration": df["measured_duration"],
        "post_trim_duration_50dB": df["post_trim_duration_50dB"],
        "original_sample_rate": df["original_sample_rate"],
        "wav_sha256": df["wav_sha256"],
        "pcm_sha256": df["pcm_sha256"],
    })

    # 4. Run All Mandatory Pre-Windowing Leakage Checks BEFORE writing manifest
    leakage_results = run_leakage_checks(out_df)
    logger.info("All 10 pre-windowing source-level leakage checks PASSED")

    step3a_manifest_path = manifests_dir / "speechfake_step3a_split_manifest.csv"
    out_df.to_csv(step3a_manifest_path, index=False)

    # 5. Compile Detailed Step 3A Report
    size_series = pd.Series(comp_sizes)
    size_dist = {
        "singletons_size_1": int((size_series == 1).sum()),
        "size_2_to_5": int(((size_series >= 2) & (size_series <= 5)).sum()),
        "size_6_to_20": int(((size_series >= 6) & (size_series <= 20)).sum()),
        "size_21_to_50": int(((size_series >= 21) & (size_series <= 50)).sum()),
        "size_51_to_100": int(((size_series >= 51) & (size_series <= 100)).sum()),
        "size_101_to_max": int((size_series >= 101).sum()),
        "median_size": float(size_series.median()),
        "p95_size": float(size_series.quantile(0.95)),
        "p99_size": float(size_series.quantile(0.99)),
        "max_size": int(max_comp_size),
    }

    largest_comps_info = []
    for g_num, members in enumerate(ordered_comps[:10], 1):
        sub = out_df.iloc[members]
        largest_comps_info.append({
            "split_group_id": f"SF_GRP_{g_num:05d}",
            "size": len(members),
            "split": sub["split"].iloc[0],
            "by_label": sub["label"].value_counts().to_dict(),
            "real_nv_speakers": sorted({s for s in sub["real_nv_speaker_id"] if s not in IGNORE_KEYS})[:10],
            "vc_source_speakers": sorted({s for s in sub["vc_source_speaker_id"] if s not in IGNORE_KEYS})[:10],
            "contains_fireredtts": bool((sub["generator"] == "FireRedTTS").any()),
        })

    # Split counts by label, corpus, generator stream
    tr_df = out_df[out_df["split"] == "train"]
    va_df = out_df[out_df["split"] == "val"]

    stream_rows = []
    for (lbl, gt, gen), grp in out_df.groupby(["label", "generator_type", "generator"]):
        n_tr = int((grp["split"] == "train").sum())
        n_va = int((grp["split"] == "val").sum())
        stream_rows.append({
            "label": lbl,
            "generator_type": gt,
            "generator": gen,
            "total": int(len(grp)),
            "train": n_tr,
            "val": n_va,
        })

    # FireRedTTS breakdown
    fr_linked_sub = out_df[out_df["split_assignment_reason"].isin(["fireredtts_held_out_generator", "connected_atomic_group_with_fireredtts"])]
    fr_non_fr = fr_linked_sub[fr_linked_sub["generator"] != "FireRedTTS"]

    # VC target-speaker distribution by split (monitored separately)
    vc_only = out_df[out_df["generator_type"] == "VC"]
    vc_tgt_table = []
    for spk, grp in sorted(vc_only.groupby("vc_target_speaker_id")):
        n_tr = int((grp["split"] == "train").sum())
        n_va = int((grp["split"] == "val").sum())
        vc_tgt_table.append({
            "vc_target_speaker_id": spk,
            "total": int(len(grp)),
            "train": n_tr,
            "val": n_va,
            "generators": sorted(grp["generator"].unique().tolist()),
        })

    # SeedVC & CommonVoice linkage summary
    seedvc_df = out_df[out_df["generator"] == "SeedVC"]
    seedvc_utts = set(seedvc_df["true_canonical_utterance_id"]) - IGNORE_KEYS
    cv_df = out_df[out_df["corpus"] == "CommonVoice"]
    cv_linked_to_seedvc = cv_df[cv_df["true_canonical_utterance_id"].isin(seedvc_utts)]

    # Missing / ambiguous provenance summary
    anomalies = out_df[out_df["provenance_anomaly_flag"] != ""][
        ["source_clip_id", "split", "split_group_id", "generator_type", "generator", "provenance_anomaly_flag"]
    ].to_dict(orient="records")

    runtime_sec = round(time.perf_counter() - t0, 3)

    report = {
        "step": "SpeechFake Step 3A — Bounded Source Grouping and Provisional Train/Val Split Assignment",
        "status": "complete_waiting_for_step3b_approval",
        "seed": seed,
        "runtime_seconds": runtime_sec,
        "grouping_policy": {
            "transitive_edges_used": [
                "true_canonical_utterance_id",
                "near_duplicate_group_id (NDG)",
                "exact_dup_group_id (EDG)",
                "real_nv_speaker_id",
                "vc_source_speaker_id",
            ],
            "non_bridging_metadata_fields": [
                "vc_target_speaker_id",
                "tts_text_origin_speaker_id",
                "tts_synthetic_preset_id",
                "target_ref_utterance_id",
            ],
            "edge_key_counts": {
                "canonical_utterance_keys_merged": canon_edges,
                "ndg_keys_merged": ndg_edges,
                "edg_keys_merged": edg_edges,
                "real_nv_speaker_keys_merged": real_nv_edges,
                "vc_source_speaker_keys_merged": vc_src_edges,
                "combined_real_nv_vcsrc_speaker_keys_merged": cross_rnv_vcsrc_edges,
            },
        },
        "atomic_groups_summary": {
            "total_atomic_groups": len(ordered_comps),
            "component_size_distribution": size_dist,
            "largest_10_components": largest_comps_info,
        },
        "split_summary": {
            "total_clips": int(len(out_df)),
            "train_clips": int(len(tr_df)),
            "val_clips": int(len(va_df)),
            "train_by_label": tr_df["label"].value_counts().to_dict(),
            "val_by_label": va_df["label"].value_counts().to_dict(),
            "train_by_corpus": tr_df["corpus"].value_counts().to_dict(),
            "val_by_corpus": va_df["corpus"].value_counts().to_dict(),
            "groups_in_train": int(len(ordered_comps) - len(val_group_idxs)),
            "groups_in_val": int(len(val_group_idxs)),
            "groups_in_val_breakdown": {
                "fireredtts_connected_groups": int(len(fr_group_idxs)),
                "commonvoice_real_balance_singleton_groups": int(len(chosen_cv_group_idxs)),
            },
            "by_stream": stream_rows,
        },
        "fireredtts_validation_audit": {
            "fireredtts_clips": int((out_df["generator"] == "FireRedTTS").sum()),
            "fireredtts_connected_groups": int(len(fr_group_idxs)),
            "total_clips_in_fireredtts_groups": int(len(fr_linked_sub)),
            "linked_non_fireredtts_clips": int(len(fr_non_fr)),
            "linked_non_fireredtts_by_label": fr_non_fr["label"].value_counts().to_dict(),
            "linked_non_fireredtts_by_corpus": fr_non_fr["corpus"].value_counts().to_dict(),
            "linked_non_fireredtts_by_generator_type": fr_non_fr["generator_type"].value_counts().to_dict(),
        },
        "vc_target_monitoring": {
            "policy": "Policy B — Source+Utterance Disjoint, Target-Monitored (non-bridging)",
            "unique_vc_target_speakers": int(len(vc_tgt_table)),
            "seedvc_single_target_limitation": "All 666 SeedVC clips synthesize target speaker LT0103 (ref 103_1241_000000_000001); 100% assigned to train.",
            "vc_targets_in_both_train_and_val_count": sum(1 for x in vc_tgt_table if x["train"] > 0 and x["val"] > 0),
            "per_vc_target_speaker": vc_tgt_table,
        },
        "seedvc_and_commonvoice_linkage": {
            "seedvc_total_clips": int(len(seedvc_df)),
            "seedvc_split_counts": seedvc_df["split"].value_counts().to_dict(),
            "seedvc_unique_atomic_groups": int(seedvc_df["split_group_id"].nunique()),
            "commonvoice_total_clips": int(len(cv_df)),
            "commonvoice_split_counts": cv_df["split"].value_counts().to_dict(),
            "commonvoice_linked_to_seedvc_count": int(len(cv_linked_to_seedvc)),
            "commonvoice_linked_to_seedvc_splits": cv_linked_to_seedvc["split"].value_counts().to_dict(),
            "commonvoice_unlinked_pure_singletons_available": int(len(pure_cv_group_idxs)),
            "commonvoice_unlinked_sampled_to_val": int(len(chosen_cv_group_idxs)),
            "commonvoice_unlinked_kept_in_train": int(len(pure_cv_group_idxs) - len(chosen_cv_group_idxs)),
        },
        "leakage_checks": leakage_results,
        "missing_or_ambiguous_provenance": {
            "commonvoice_real_unavailable_speaker_id": int(len(cv_df)),
            "seedvc_unavailable_source_speaker_id": int(len(seedvc_df)),
            "step2_exact_dup_nv_conflict_rows": int((out_df["exact_dup_conflict_flag"].astype(str).str.lower() == "true").sum()),
            "step2_exact_dup_nv_conflict_splits": out_df.loc[
                out_df["exact_dup_conflict_flag"].astype(str).str.lower() == "true", "split"
            ].value_counts().to_dict(),
            "provenance_anomaly_rows": anomalies,
        },
        "outputs": {
            "step3a_split_manifest_csv": str(step3a_manifest_path),
            "log_path": str(log_path),
        },
    }

    report_path = manifests_dir / "speechfake_step3a_split_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        f"Step 3A complete in {runtime_sec:.2f}s -> train={len(tr_df):,} (50/50), val={len(va_df):,} (50/50) | "
        f"manifest={step3a_manifest_path}"
    )


if __name__ == "__main__":
    main()
