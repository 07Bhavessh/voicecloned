"""Stage 3 Read-Only Numerical & Provenance Reconciliation Audit (Issues 1-5 + Step 2 v2 Verification)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

NON_CANONICAL_ANOMALIES = {"1", "tmp_cn"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 Read-Only Numerical Reconciliation Audit.")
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


def analyze_graph(df: pd.DataFrame, edge_description: str, key_groups: list[list[int]], active_mask: pd.Series) -> dict:
    """Build a standalone relationship graph over all 40,000 rows without cross-type bridging."""
    uf = UnionFind(len(df))
    active_edge_keys = 0
    for idxs in key_groups:
        if len(idxs) > 1:
            active_edge_keys += 1
            head = idxs[0]
            for j in idxs[1:]:
                uf.union(head, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(len(df)):
        comps[uf.find(i)].append(i)

    ordered = sorted(comps.values(), key=lambda m: (-len(m), m[0]))
    multi = [m for m in ordered if len(m) > 1]
    cross_lbl = sum(1 for m in multi if len({df.at[i, "label"] for i in m}) > 1)
    top5 = [len(m) for m in ordered[:5]]

    # Also summarize restricted to the rows participating in this relation
    active_indices = [i for i, flag in enumerate(active_mask) if flag]
    active_comps: dict[int, list[int]] = defaultdict(list)
    for i in active_indices:
        active_comps[uf.find(i)].append(i)
    active_ordered = sorted(active_comps.values(), key=lambda m: (-len(m), m[0]))

    return {
        "edge_definition": edge_description,
        "participating_rows": int(len(active_indices)),
        "distinct_shared_edge_keys": int(active_edge_keys),
        "participating_components_total": int(len(active_ordered)),
        "full_40k_components_total": int(len(ordered)),
        "multi_member_components": int(len(multi)),
        "rows_in_multi_member_components": int(sum(len(m) for m in multi)),
        "largest_component_size": int(top5[0]) if top5 else 0,
        "top_5_component_sizes": top5,
        "cross_label_components": int(cross_lbl),
    }


def collect_key_groups(series: pd.Series, mask: pd.Series, ignore_vals: set[str]) -> list[list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, (flag, val) in enumerate(zip(mask, series)):
        if flag and val and val not in ignore_vals:
            groups[val].append(idx)
    return list(groups.values())


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))
    logger, log_path = setup_logger("speechfake_stage3_reconciliation", cfg["paths"]["logs_dir"])

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    v2_path = manifests_dir / "speechfake_step2_v2_manifest.csv"
    s3_path = manifests_dir / "speechfake_stage3_overlap_manifest.csv"
    utt_path = manifests_dir / "speechfake_stage3_utterance_overlap.csv"
    cross_path = manifests_dir / "speechfake_stage3_cross_generator_overlap.csv"
    s3_rep_path = manifests_dir / "speechfake_stage3_overlap_report.json"

    v2 = pd.read_csv(v2_path, keep_default_na=False)
    s3 = pd.read_csv(s3_path, keep_default_na=False)
    utt_df = pd.read_csv(utt_path, keep_default_na=False)
    cross_df = pd.read_csv(cross_path, keep_default_na=False)
    s3_rep = json.loads(s3_rep_path.read_text(encoding="utf-8"))

    # 0. Exact alignment & integrity against Step 2 v2 manifest
    assert len(v2) == 40000 and len(s3) == 40000
    exact_row_alignment = bool((v2["csv_rel_path"] == s3["csv_rel_path"]).all())
    exact_label_alignment = bool((v2["label"] == s3["label"]).all())
    exact_gen_alignment = bool(((v2["generator_type"] == s3["generator_type"]) & (v2["generator"] == s3["generator"])).all())

    # Issue 1: REAL-FAKE genuine human speaker overlap reconciliation
    real_spks = set(s3.loc[(s3["label"] == "real") & (s3["acoustic_target_speaker_type"] == "genuine_human"), "acoustic_target_speaker_id"])
    nv_spks = set(s3.loc[s3["generator_type"] == "NV", "acoustic_target_speaker_id"])
    vc_tgt_spks = set(s3.loc[(s3["generator_type"] == "VC") & (s3["acoustic_target_speaker_type"] == "genuine_human"), "acoustic_target_speaker_id"])
    vc_src_spks = set(s3.loc[(s3["generator_type"] == "VC") & (s3["acoustic_source_speaker_type"] == "genuine_human"), "acoustic_source_speaker_id"])

    r_nv = real_spks & nv_spks
    r_tgt = real_spks & vc_tgt_spks
    r_src = real_spks & vc_src_spks
    union_all = r_nv | r_tgt | r_src

    incl_excl = (
        len(r_nv)
        + len(r_tgt)
        + len(r_src)
        - len(r_nv & r_tgt)
        - len(r_nv & r_src)
        - len(r_tgt & r_src)
        + len(r_nv & r_tgt & r_src)
    )

    excl_nv_only = sorted(r_nv - r_tgt - r_src)
    excl_tgt_only = sorted(r_tgt - r_nv - r_src)
    excl_src_only = sorted(r_src - r_nv - r_tgt)
    excl_nv_tgt = sorted((r_nv & r_tgt) - r_src)
    excl_nv_src = sorted((r_nv & r_src) - r_tgt)
    excl_tgt_src = sorted((r_tgt & r_src) - r_nv)
    excl_all_three = sorted(r_nv & r_tgt & r_src)

    issue1 = {
        "discrepancy_classification": "Genuine overlap between categories",
        "explanation": (
            "The counts 203 (REAL&NV), 29 (REAL&VC-target), and 334 (REAL&VC-source) sum to 566 because the same "
            "LibriTTS/VCTK human speakers appear in multiple FAKE categories. Every one of the 29 REAL&VC-target speakers "
            "also appears in both NV and VC-source, and 167 additional speakers appear in both NV and VC-source. "
            "By inclusion-exclusion, the unique union is 203 + 29 + 334 - 29 - 196 - 29 + 29 = 341."
        ),
        "unique_speaker_counts": {
            "real_known_human": len(real_spks),
            "nv_known_human": len(nv_spks),
            "vc_target_known_human": len(vc_tgt_spks),
            "vc_source_known_human": len(vc_src_spks),
            "real_intersect_nv": len(r_nv),
            "real_intersect_vc_target": len(r_tgt),
            "real_intersect_vc_source": len(r_src),
            "naive_sum": len(r_nv) + len(r_tgt) + len(r_src),
            "union_unique_real_fake_acoustic_human": len(union_all),
        },
        "pairwise_and_triple_intersections": {
            "nv_and_vc_target": len(r_nv & r_tgt),
            "nv_and_vc_source": len(r_nv & r_src),
            "vc_target_and_vc_source": len(r_tgt & r_src),
            "all_three": len(r_nv & r_tgt & r_src),
            "inclusion_exclusion_check": incl_excl,
        },
        "mutually_exclusive_partition_of_341": {
            "nv_only": len(excl_nv_only),
            "vc_target_only": len(excl_tgt_only),
            "vc_source_only": len(excl_src_only),
            "nv_and_vc_target_only": len(excl_nv_tgt),
            "nv_and_vc_source_only": len(excl_nv_src),
            "vc_target_and_vc_source_only": len(excl_tgt_src),
            "all_three_nv_vctgt_vcsrc": len(excl_all_three),
            "sum_check": (
                len(excl_nv_only)
                + len(excl_tgt_only)
                + len(excl_src_only)
                + len(excl_nv_tgt)
                + len(excl_nv_src)
                + len(excl_tgt_src)
                + len(excl_all_three)
            ),
        },
        "speaker_id_lists": {
            "real_intersect_nv": sorted(r_nv),
            "real_intersect_vc_target": sorted(r_tgt),
            "real_intersect_vc_source": sorted(r_src),
            "all_three_intersection": excl_all_three,
            "nv_only": excl_nv_only,
            "vc_source_only_count": len(excl_src_only),
            "union_all_341": sorted(union_all),
        },
    }

    # Issue 2: Genuine human speaker population accounting (9,998 vs 9,332 -> missing 666 SeedVC)
    s3["has_human"] = s3["involved_human_speakers"] != "unavailable"
    pop_rows = []
    for (lbl, corp_or_gt, gen, tgt_t, src_t, has_h), grp in s3.groupby(
        ["label", "generator_type", "generator", "acoustic_target_speaker_type", "acoustic_source_speaker_type", "has_human"]
    ):
        pop_rows.append({
            "label": lbl,
            "generator_type": corp_or_gt,
            "generator": gen,
            "target_speaker_type": tgt_t,
            "source_speaker_type": src_t,
            "counted_in_known_human_involved": bool(has_h),
            "clip_count": int(len(grp)),
        })
    pop_df = pd.DataFrame(pop_rows)
    zero_shot_vc_gens = ["CosyVoice", "FishSpeech", "GPTSoVITS", "OpenVoice", "OpenVoiceTTS"]
    nv_cnt = int((s3["generator_type"] == "NV").sum())
    zs_vc_cnt = int(((s3["generator_type"] == "VC") & s3["generator"].isin(zero_shot_vc_gens)).sum())
    sg_cnt = int((s3["generator"] == "StarGAN").sum())
    svc_cnt = int((s3["generator"] == "SeedVC").sum())
    tts_cnt = int((s3["generator_type"] == "TTS").sum())

    issue2 = {
        "discrepancy_classification": "Reporting error / omission in summary breakdown + Genuine identity classification distinction",
        "explanation": (
            "5,336 (NV) + 3,330 (5 zero-shot VC streams) + 666 (StarGAN) = 9,332. The missing 666 clips are VC|SeedVC. "
            "All 666 SeedVC clips have target_speaker_id='LT0103' (genuine_human) while their CommonVoice source_speaker_id is "
            "'unavailable'. Because involved_human_speakers includes any known human target OR source speaker, SeedVC is included "
            "in 9,998 = 5,336 + 3,330 + 666 + 666. Meanwhile, all 10,002 TTS clips have synthetic_preset target IDs ('TTSxxx') "
            "and 'none' acoustic source human speaker."
        ),
        "reconciled_totals": {
            "fake_nv": nv_cnt,
            "fake_vc_zero_shot_5_streams": zs_vc_cnt,
            "fake_vc_stargan": sg_cnt,
            "fake_vc_seedvc_target_known_source_unavailable": svc_cnt,
            "fake_known_human_involved_total": nv_cnt + zs_vc_cnt + sg_cnt + svc_cnt,
            "fake_dual_human_known_clips": int((s3["voice_role"] == "vc_dual_human_identities").sum() + nv_cnt),
            "fake_target_known_source_missing_or_unresolved": svc_cnt + int((s3["voice_role"] == "vc_target_known_source_unresolved").sum()),
            "fake_tts_synthetic_preset": tts_cnt,
            "fake_total": nv_cnt + zs_vc_cnt + sg_cnt + svc_cnt + tts_cnt,
            "real_known_human_libritts_vctk": int(((s3["label"] == "real") & (s3["corpus"].isin(["LibriTTS", "VCTK"]))).sum()),
            "real_unavailable_commonvoice": int((s3["corpus"] == "CommonVoice").sum()),
            "real_total": int((s3["label"] == "real").sum()),
            "grand_total_reconciled": int(len(s3)),
        },
        "per_stream_counts_from_v2": v2.groupby(["label", "generator_type", "generator"]).size().reset_index(name="clips").to_dict(orient="records"),
    }

    # Issue 3: Cross-generator stream-pair accounting (475 vs 58 + 402 -> 15 missing)
    cross_df["cat_a"] = cross_df["stream_a"].str.split("|").str[0]
    cross_df["cat_b"] = cross_df["stream_b"].str.split("|").str[0]
    cross_df["pair_class"] = [
        "REAL-REAL" if a == "REAL" and b == "REAL" else ("FAKE-FAKE" if a == "FAKE" and b == "FAKE" else "REAL-FAKE")
        for a, b in zip(cross_df["cat_a"], cross_df["cat_b"])
    ]
    cross_df["has_utt"] = cross_df["shared_true_canonical_utterances"] > 0
    cross_df["has_spk"] = cross_df["shared_involved_human_speakers"] > 0

    missing_15 = cross_df[~cross_df["has_utt"]].copy()
    utt_only_df = cross_df[cross_df["has_utt"] & (~cross_df["has_spk"])]
    both_df = cross_df[cross_df["has_utt"] & cross_df["has_spk"]]

    issue3 = {
        "discrepancy_classification": "Reporting error + Counting-method difference",
        "explanation": (
            "The Stage 3 overlap table kept any stream pair with shared_utterances > 0 OR shared_human_speakers > 0 (475 pairs out of 33*32/2 = 528 possible). "
            "However, the JSON summary only printed pairs with shared_utterances > 0 (58 REAL-FAKE + 402 FAKE-FAKE = 460), omitting the 15 pairs that overlap "
            "exclusively via shared human speakers with 0 shared utterances (1 REAL-FAKE + 14 FAKE-FAKE)."
        ),
        "total_possible_stream_pairs_33_choose_2": 33 * 32 // 2,
        "non_overlapping_stream_pairs": 528 - len(cross_df),
        "overlapping_stream_pairs_total": int(len(cross_df)),
        "mutually_exclusive_3x3_matrix": {
            "REAL-REAL": {
                "utterance_only": int(((cross_df["pair_class"] == "REAL-REAL") & cross_df["has_utt"] & (~cross_df["has_spk"])).sum()),
                "speaker_only": int(((cross_df["pair_class"] == "REAL-REAL") & (~cross_df["has_utt"]) & cross_df["has_spk"]).sum()),
                "both_utterance_and_speaker": int(((cross_df["pair_class"] == "REAL-REAL") & cross_df["has_utt"] & cross_df["has_spk"]).sum()),
                "subtotal": int((cross_df["pair_class"] == "REAL-REAL").sum()),
            },
            "REAL-FAKE": {
                "utterance_only": int(((cross_df["pair_class"] == "REAL-FAKE") & cross_df["has_utt"] & (~cross_df["has_spk"])).sum()),
                "speaker_only": int(((cross_df["pair_class"] == "REAL-FAKE") & (~cross_df["has_utt"]) & cross_df["has_spk"]).sum()),
                "both_utterance_and_speaker": int(((cross_df["pair_class"] == "REAL-FAKE") & cross_df["has_utt"] & cross_df["has_spk"]).sum()),
                "subtotal": int((cross_df["pair_class"] == "REAL-FAKE").sum()),
            },
            "FAKE-FAKE": {
                "utterance_only": int(((cross_df["pair_class"] == "FAKE-FAKE") & cross_df["has_utt"] & (~cross_df["has_spk"])).sum()),
                "speaker_only": int(((cross_df["pair_class"] == "FAKE-FAKE") & (~cross_df["has_utt"]) & cross_df["has_spk"]).sum()),
                "both_utterance_and_speaker": int(((cross_df["pair_class"] == "FAKE-FAKE") & cross_df["has_utt"] & cross_df["has_spk"]).sum()),
                "subtotal": int((cross_df["pair_class"] == "FAKE-FAKE").sum()),
            },
        },
        "reconciled_sum_475": int(len(utt_only_df) + len(both_df) + len(missing_15)),
        "missing_15_speaker_only_pairs": missing_15[
            ["stream_a", "stream_b", "pair_class", "shared_true_canonical_utterances", "shared_involved_human_speakers"]
        ].to_dict(orient="records"),
    }

    # Issue 4: Canonical utterance reconciliation (3,312 vs 3,995 vs 686 vs 1,754 vs 1,455 across 23 refs)
    valid_s3 = s3[~s3["true_canonical_utterance_id"].isin(NON_CANONICAL_ANOMALIES)].copy()
    step2_cnts = s3["canonical_utterance_id"].value_counts()
    step2_multi_ids = set(step2_cnts[step2_cnts > 1].index)
    true_cnts = valid_s3["true_canonical_utterance_id"].value_counts()
    true_multi_ids = set(true_cnts[true_cnts > 1].index)

    g_to_step2 = defaultdict(set)
    for tc, sc in zip(valid_s3["true_canonical_utterance_id"], valid_s3["canonical_utterance_id"]):
        if tc in true_multi_ids:
            g_to_step2[tc].add(sc)

    unchanged_cnt = 0
    expanded_cnt = 0
    merged_cnt = 0
    newly_formed_ids = []
    for tc, scs in g_to_step2.items():
        n_step2_multi = sum(sc in step2_multi_ids for sc in scs)
        if n_step2_multi > 1:
            merged_cnt += 1
        elif n_step2_multi == 1 and len(scs) == 1:
            unchanged_cnt += 1
        elif n_step2_multi == 1 and len(scs) > 1:
            expanded_cnt += 1
        else:
            newly_formed_ids.append(tc)

    ndg_zero_cnt = int((utt_df["step2_ndg_count"] == 0).sum())
    ndg_two_rows = utt_df[utt_df["step2_ndg_count"] == 2][
        ["true_canonical_utterance_id", "clip_count", "step2_ndg_ids", "streams"]
    ].to_dict(orient="records")
    newly_formed_with_ndg = utt_df[
        utt_df["true_canonical_utterance_id"].isin(newly_formed_ids) & (utt_df["step2_ndg_count"] > 0)
    ][["true_canonical_utterance_id", "clip_count", "step2_ndg_ids", "streams"]].to_dict(orient="records")

    # Verify zero unrelated utterance merges (strict regex identity)
    invalid_merges = 0
    for uid, scs in g_to_step2.items():
        for sc in scs:
            norm = re.sub(r"_p\d+$", "", sc[:-4] if sc.endswith("_gen") else sc)
            if norm != uid and not (uid.startswith("common_voice_en_") and sc == uid):
                invalid_merges += 1

    # Zero-shot VC 23 target ref utterances vs true_canonical_utterance_id
    vc5 = s3[s3["generator"].isin(zero_shot_vc_gens) & (s3["generator_type"] == "VC")]
    vc5_refs = vc5["target_ref_utterance_id"].value_counts()
    matched_refs = []
    for r_utt, n_vc in vc5_refs.items():
        n_canon = int(true_cnts.get(r_utt, 0))
        if n_canon > 0:
            matched_refs.append({
                "target_ref_utterance_id": r_utt,
                "vc_clips_using_this_ref": int(n_vc),
                "matching_canonical_utterance_clips": n_canon,
                "pair_edges_n_vc_times_n_canon": int(n_vc * n_canon),
            })

    issue4 = {
        "discrepancy_classification": "Counting-method difference + Normalization fix revealing Step 2 gaps",
        "definitions": {
            "3312_step2_canonical_multi_member_groups": "Distinct canonical_utterance_id stems with >=2 clips BEFORE stripping NV _gen and StarGAN _pXXX.",
            "3995_stage3_true_canonical_multi_member_groups": "Distinct true_canonical_utterance_id stems with >=2 clips AFTER stripping NV _gen (2,254 rows) and StarGAN _pXXX (666 rows).",
            "686_newly_identified_unlinked_groups": (
                "687 brand-new multi-member utterance groups formed purely from Step 2 singletons MINUS 1 group "
                "(4214_7146_000060_000001) that Step 2 already caught acoustically via NDG_02072 = 686 with step2_ndg_count == 0."
            ),
            "1754_cross_label_groups": "Subset of the 3,995 groups containing both REAL and FAKE clips.",
            "1455_target_ref_cross_links": (
                "Directed pair count sum(n_vc_using_ref * n_manifest_clips_with_ref_as_utterance) across the 9 of 23 zero-shot VC "
                "target-reference utterances that also appear as spoken canonical utterances in the 40,000-clip set."
            ),
        },
        "exact_evolution_from_3312_to_3995": {
            "unchanged_step2_groups": unchanged_cnt,
            "step2_groups_expanded_by_stripped_singletons": expanded_cnt,
            "merged_step2_multi_groups_2_into_1": merged_cnt,
            "step2_multi_ids_reconciled_check": unchanged_cnt + expanded_cnt + 2 * merged_cnt,
            "newly_formed_from_step2_singletons": len(newly_formed_ids),
            "stage3_true_canonical_groups_reconciled_check": unchanged_cnt + expanded_cnt + merged_cnt + len(newly_formed_ids),
            "newly_formed_already_linked_by_step2_acoustic_ndg": newly_formed_with_ndg,
            "step2_ndg_count_zero_groups": ndg_zero_cnt,
            "merged_2_ndg_groups_examples": ndg_two_rows,
            "invalid_merges_verified_zero": invalid_merges,
        },
        "vc_target_ref_audit": {
            "unique_zero_shot_vc_target_refs": int(len(vc5_refs)),
            "target_refs_present_as_spoken_utterance": int(len(matched_refs)),
            "total_vc_clips_referencing_those_9_utterances": int(sum(x["vc_clips_using_this_ref"] for x in matched_refs)),
            "total_pair_edges_1455": int(sum(x["pair_edges_n_vc_times_n_canon"] for x in matched_refs)),
            "matched_refs_detail": matched_refs,
        },
    }

    # Issue 5: Separate Connected-Component Graphs (no cross-role conflation)
    ignore_vals = {"", "unavailable", "none", "singleton"} | NON_CANONICAL_ANOMALIES

    m_canon = pd.Series(True, index=s3.index)
    g_canon = collect_key_groups(s3["true_canonical_utterance_id"], m_canon, ignore_vals)

    m_real_nv = (s3["label"] == "real") | (s3["generator_type"] == "NV")
    m_ac_single = m_real_nv & (s3["acoustic_target_speaker_type"] == "genuine_human")
    g_ac_single = collect_key_groups(s3["acoustic_target_speaker_id"], m_ac_single, ignore_vals)

    m_vc_src = (s3["generator_type"] == "VC") & (s3["acoustic_source_speaker_type"] == "genuine_human")
    g_vc_src = collect_key_groups(s3["acoustic_source_speaker_id"], m_vc_src, ignore_vals)

    m_vc_tgt = (s3["generator_type"] == "VC") & (s3["acoustic_target_speaker_type"] == "genuine_human")
    g_vc_tgt = collect_key_groups(s3["acoustic_target_speaker_id"], m_vc_tgt, ignore_vals)

    m_tts_txt = (s3["generator_type"] == "TTS") & (s3["text_source_speaker_id"] != "unavailable")
    g_tts_txt = collect_key_groups(s3["text_source_speaker_id"], m_tts_txt, ignore_vals)

    # Diagnostic bipartite union: REAL+NV + VC_src + VC_tgt (NO TTS text-origin!)
    vc_bipartite_groups: dict[str, list[int]] = defaultdict(list)
    for i, hs in enumerate(s3["involved_human_speakers"]):
        if hs != "unavailable":
            for spk in hs.split("|"):
                vc_bipartite_groups[spk].append(i)

    graph1 = analyze_graph(s3, "Same true_canonical_utterance_id (excluding anomalies '1', 'tmp_cn')", g_canon, ~s3["true_canonical_utterance_id"].isin(NON_CANONICAL_ANOMALIES))
    graph2 = analyze_graph(s3, "Same genuine_human speaker in single-speaker audio (REAL LibriTTS/VCTK + FAKE NV only)", g_ac_single, m_ac_single)
    graph3 = analyze_graph(s3, "Same VC source human speaker (StarGAN + 5 zero-shot VC; SeedVC source unavailable)", g_vc_src, m_vc_src)
    graph4 = analyze_graph(s3, "Same VC target human speaker (SeedVC LT0103 + StarGAN 10 VCTK + zero-shot VC target)", g_vc_tgt, m_vc_tgt)
    graph5 = analyze_graph(s3, "Same TTS text-origin speaker ONLY (sentence author, NOT spoken acoustic voice)", g_tts_txt, m_tts_txt)
    graph_bipartite = analyze_graph(
        s3,
        "Diagnostic: Union of Graph 2 + Graph 3 + Graph 4 via involved_human_speakers (without utterances or TTS)",
        list(vc_bipartite_groups.values()),
        s3["involved_human_speakers"] != "unavailable",
    )

    issue5 = {
        "discrepancy_classification": "Genuine structural property (bipartite VC target x source graph) + Unresolved splitting design requirement",
        "explanation": (
            "Each individual relation is compact: canonical utterances have max component size 5; single-speaker REAL+NV max is 106; "
            "VC source speaker max is 49; VC target speaker max is 864 (LT1034 across 4 zero-shot VC streams + SeedVC LT0103=666); "
            "TTS text-origin speaker max is 77. However, combining VC source and VC target human speakers turns 3,995 dual-identity VC "
            "clips into bipartite bridges linking 260-280 source speakers across 8-20 target speakers, collapsing 15,929 clips into one "
            "component (18,353 once canonical utterances are also merged; 25,825 if TTS text-origin speaker is also bridged)."
        ),
        "separate_graphs": {
            "graph_1_canonical_source_utterance": graph1,
            "graph_2_acoustic_human_speaker_single_source_real_nv": graph2,
            "graph_3_vc_source_speaker_identity": graph3,
            "graph_4_vc_target_speaker_identity": graph4,
            "graph_5_tts_text_origin_speaker_not_acoustic": graph5,
            "diagnostic_vc_bipartite_bridge_human_speakers": graph_bipartite,
            "previously_reported_combined_graph_a": s3_rep["split_readiness_connected_components"]["graph_a_acoustic_human_speakers_and_utterances"],
            "previously_reported_combined_graph_b": s3_rep["split_readiness_connected_components"]["graph_b_including_tts_text_origin_speakers"],
        },
    }

    report = {
        "audit": "Stage 3 Numerical & Provenance Reconciliation Report (Read-Only)",
        "preserved_files_verified": {
            "step2_v2_manifest_rows": int(len(v2)),
            "stage3_overlap_manifest_rows": int(len(s3)),
            "exact_row_alignment": exact_row_alignment,
            "exact_label_alignment": exact_label_alignment,
            "exact_generator_alignment": exact_gen_alignment,
            "duplicate_csv_rel_path_count": int(len(s3) - s3["csv_rel_path"].nunique()),
            "empty_critical_fields": {
                c: int((s3[c] == "").sum())
                for c in ["csv_rel_path", "path", "label", "generator", "generator_type", "speaker_id", "true_canonical_utterance_id"]
            },
        },
        "issue_1_real_fake_speaker_overlap": issue1,
        "issue_2_genuine_human_population": issue2,
        "issue_3_cross_generator_stream_pairs": issue3,
        "issue_4_canonical_utterance_reconciliation": issue4,
        "issue_5_separate_relationship_graphs": issue5,
    }

    out_path = manifests_dir / "speechfake_stage3_reconciliation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"Reconciliation complete -> {out_path}")
    logger.info(f"Log saved -> {log_path}")


if __name__ == "__main__":
    main()
