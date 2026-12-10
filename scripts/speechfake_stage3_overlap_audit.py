"""Stage 3: Dedicated Speaker, SeedVC, Source-Utterance, and Cross-Generator Overlap Audit (Read-Only on Audio)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

LIBRITTS_STEM_RE = re.compile(r"^(\d+)_\d+_\d+_\d+$")
VCTK_STEM_RE = re.compile(r"^p(\d+)_\d+$")
CV_STEM_RE = re.compile(r"(common_voice_en_\d+)$")
STARGAN_SUFFIX_RE = re.compile(r"_p(\d+)$")
NON_CANONICAL_ANOMALIES = {"1", "tmp_cn"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3: SpeechFake speaker, SeedVC, source-utterance, and cross-generator overlap audit."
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


def human_speaker_from_stem(stem: str) -> tuple[str, str]:
    """Infer standardized LTxxxx / VCxxxx speaker ID from a LibriTTS or VCTK utterance stem."""
    m_lt = LIBRITTS_STEM_RE.match(stem)
    if m_lt:
        return f"LT{int(m_lt.group(1)):04d}", "genuine_human"
    m_vc = VCTK_STEM_RE.match(stem)
    if m_vc:
        return f"VC{int(m_vc.group(1)):04d}", "genuine_human"
    return "unavailable", "unavailable"


def parse_row_provenance(row: dict) -> dict:
    """Separate target speaker, source speaker, synthetic preset, ref utterance, and true canonical utterance."""
    rel = str(row["csv_rel_path"])
    label = str(row["label"])
    gt = str(row["generator_type"])
    gen = str(row["generator"])
    recorded_spk = str(row["speaker_id"])
    recorded_spk_type = str(row["speaker_id_type"])

    parts = rel.split("/")
    fn = parts[-1]
    stem = fn[:-4] if fn.endswith(".wav") else fn
    base = stem.split("@")[-1]

    target_ref_utt = ""
    anomalies: list[str] = []

    if label == "real":
        true_canon = base
        if row["corpus"] == "CommonVoice":
            role = "genuine_human_unidentified"
            tgt_spk, tgt_type = "unavailable", "unavailable"
            src_spk, src_type = "unavailable", "unavailable"
            text_spk = "unavailable"
            preset = "none"
        else:
            role = "genuine_human"
            tgt_spk, tgt_type = recorded_spk, recorded_spk_type
            src_spk, src_type = recorded_spk, recorded_spk_type
            text_spk = recorded_spk
            preset = "none"

    elif gt == "NV":
        role = "vocoded_human"
        true_canon = base[:-4] if base.endswith("_gen") else base
        tgt_spk, tgt_type = recorded_spk, recorded_spk_type
        src_spk, src_type = recorded_spk, recorded_spk_type
        text_spk = recorded_spk
        preset = "none"

    elif gt == "TTS":
        role = "synthetic_preset_tts"
        true_canon = base
        tgt_spk, tgt_type = recorded_spk, "synthetic_preset"
        src_spk, src_type = "none", "none"
        preset = recorded_spk
        inferred_spk, inferred_type = human_speaker_from_stem(base)
        text_spk = inferred_spk
        if base in NON_CANONICAL_ANOMALIES or inferred_type == "unavailable":
            anomalies.append(f"tts_nonstandard_stem:{base}")

    elif gt == "VC":
        preset = "none"
        if gen == "SeedVC":
            role = "vc_target_known_source_unavailable"
            m_cv = CV_STEM_RE.search(stem)
            true_canon = m_cv.group(1) if m_cv else stem
            prefix = stem[: m_cv.start()].rstrip("_") if m_cv else ""
            target_ref_utt = prefix
            tgt_spk, tgt_type = recorded_spk, recorded_spk_type
            src_spk, src_type = "unavailable", "unavailable"
            text_spk = "unavailable"
            if not m_cv:
                anomalies.append(f"seedvc_missing_cv_stem:{stem}")

        elif gen == "StarGAN":
            role = "vc_dual_human_identities"
            m_suf = STARGAN_SUFFIX_RE.search(base)
            true_canon = base[: m_suf.start()] if m_suf else base
            tgt_spk = f"VC{int(m_suf.group(1)):04d}" if m_suf else "unavailable"
            tgt_type = "genuine_human" if m_suf else "unavailable"
            src_spk, src_type = recorded_spk, recorded_spk_type
            text_spk = recorded_spk
            if not m_suf:
                anomalies.append(f"stargan_missing_target_suffix:{base}")

        else:
            # Zero-shot VC streams: CosyVoice_VC, Fish_VC, GPTSoVITS_VC, OpenVoice, OpenVoice_VC
            target_ref_utt = parts[3] if len(parts) >= 5 else ""
            true_canon = base
            tgt_spk, tgt_type = recorded_spk, recorded_spk_type
            src_spk, src_type = human_speaker_from_stem(base)
            text_spk = src_spk
            if base in NON_CANONICAL_ANOMALIES or src_type == "unavailable":
                role = "vc_target_known_source_unresolved"
                anomalies.append(f"vc_nonstandard_source_stem:{base}")
            else:
                role = "vc_dual_human_identities"
    else:
        role = "unknown"
        true_canon = base
        tgt_spk, tgt_type = recorded_spk, recorded_spk_type
        src_spk, src_type = "unavailable", "unavailable"
        text_spk = "unavailable"
        preset = "none"
        anomalies.append(f"unknown_generator_type:{gt}")

    involved_human: list[str] = []
    if tgt_type == "genuine_human" and tgt_spk != "unavailable":
        involved_human.append(tgt_spk)
    if src_type == "genuine_human" and src_spk != "unavailable" and src_spk not in involved_human:
        involved_human.append(src_spk)

    return {
        "voice_role": role,
        "acoustic_target_speaker_id": tgt_spk,
        "acoustic_target_speaker_type": tgt_type,
        "acoustic_source_speaker_id": src_spk,
        "acoustic_source_speaker_type": src_type,
        "synthetic_preset_id": preset,
        "text_source_speaker_id": text_spk,
        "involved_human_speakers": "|".join(involved_human) if involved_human else "unavailable",
        "target_ref_utterance_id": target_ref_utt,
        "true_canonical_utterance_id": true_canon,
        "provenance_anomaly_flag": "|".join(anomalies) if anomalies else "",
    }


def union_by_key(uf: UnionFind, keys: list[str], ignore_values: set[str]) -> int:
    """Union indices sharing identical non-ignored string keys; return distinct non-ignored keys linked."""
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, k in enumerate(keys):
        if k and k not in ignore_values:
            groups[k].append(idx)
    linked = 0
    for idxs in groups.values():
        if len(idxs) > 1:
            linked += 1
            head = idxs[0]
            for j in idxs[1:]:
                uf.union(head, j)
    return linked


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))
    logger, log_path = setup_logger("speechfake_stage3_overlap_audit", cfg["paths"]["logs_dir"])

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    v2_path = manifests_dir / "speechfake_step2_v2_manifest.csv"
    v2_nd_path = manifests_dir / "speechfake_step2_v2_near_duplicates.csv"
    dur_report_path = manifests_dir / "speechfake_duration_analysis_report.json"

    df = pd.read_csv(v2_path, keep_default_na=False)
    nd_df = pd.read_csv(v2_nd_path, keep_default_na=False)
    logger.info(f"Loaded {len(df):,} v2 rows and {len(nd_df):,} near-duplicate links (read-only audit)")

    # 1. Enrich provenance per row (non-destructive: writes new Stage 3 CSV)
    parsed_records = [parse_row_provenance(row) for row in df.to_dict(orient="records")]
    parsed_df = pd.DataFrame(parsed_records)
    out_df = pd.concat([df, parsed_df], axis=1)

    # Flag cross-speaker VC where source speaker != target speaker
    out_df["vc_cross_speaker_conversion"] = (
        (out_df["generator_type"] == "VC")
        & (out_df["acoustic_target_speaker_type"] == "genuine_human")
        & (out_df["acoustic_source_speaker_type"] == "genuine_human")
        & (out_df["acoustic_target_speaker_id"] != out_df["acoustic_source_speaker_id"])
    )

    # 2. Connected components (Graph A: acoustic speakers + utterances + refs + NDG + EDG; Graph B adds TTS text_source_speaker)
    uf_a = UnionFind(len(out_df))
    ignore_vals = {"", "unavailable", "none", "singleton"} | NON_CANONICAL_ANOMALIES

    n_canon_linked = union_by_key(uf_a, out_df["true_canonical_utterance_id"].tolist(), ignore_vals)
    n_ndg_linked = union_by_key(uf_a, out_df["near_duplicate_group_id"].tolist(), ignore_vals)
    n_edg_linked = union_by_key(uf_a, out_df["exact_dup_group_id"].tolist(), ignore_vals)

    # Link target_ref_utterance_id to rows whose true_canonical_utterance_id equals that ref utterance
    canon_index_map: dict[str, list[int]] = defaultdict(list)
    for idx, c in enumerate(out_df["true_canonical_utterance_id"]):
        if c not in ignore_vals:
            canon_index_map[c].append(idx)
    ref_cross_links = 0
    ref_groups: dict[str, list[int]] = defaultdict(list)
    for idx, r_utt in enumerate(out_df["target_ref_utterance_id"]):
        if r_utt and r_utt not in ignore_vals:
            ref_groups[r_utt].append(idx)
            for c_idx in canon_index_map.get(r_utt, []):
                uf_a.union(idx, c_idx)
                ref_cross_links += 1
    for idxs in ref_groups.values():
        if len(idxs) > 1:
            for j in idxs[1:]:
                uf_a.union(idxs[0], j)

    # Union by every involved human speaker (target + source)
    human_spk_index: dict[str, list[int]] = defaultdict(list)
    for idx, hs in enumerate(out_df["involved_human_speakers"]):
        if hs and hs != "unavailable":
            for s in hs.split("|"):
                human_spk_index[s].append(idx)
    for idxs in human_spk_index.values():
        if len(idxs) > 1:
            for j in idxs[1:]:
                uf_a.union(idxs[0], j)

    # Graph B: copy Graph A then also link TTS text_source_speaker_id to human speakers
    uf_b = UnionFind(len(out_df))
    uf_b.parent = list(uf_a.parent)
    tts_text_spk_links = 0
    for idx, row_t in enumerate(zip(out_df["generator_type"], out_df["text_source_speaker_id"])):
        gt_val, tspk = row_t
        if gt_val == "TTS" and tspk not in ignore_vals and tspk in human_spk_index:
            uf_b.union(idx, human_spk_index[tspk][0])
            tts_text_spk_links += 1

    def assign_comp_ids(uf: UnionFind, prefix: str) -> tuple[list[str], list[int], dict]:
        comps: dict[int, list[int]] = defaultdict(list)
        for i in range(len(out_df)):
            comps[uf.find(i)].append(i)
        ordered = sorted(comps.values(), key=lambda m: (-len(m), m[0]))
        cids = [""] * len(out_df)
        csizes = [1] * len(out_df)
        for c_num, members in enumerate(ordered, 1):
            cid = f"{prefix}_{c_num:05d}"
            sz = len(members)
            for m in members:
                cids[m] = cid
                csizes[m] = sz
        multi = [m for m in ordered if len(m) > 1]
        cross_lbl = sum(1 for m in multi if len({out_df.at[i, "label"] for i in m}) > 1)
        stats = {
            "total_components": len(ordered),
            "multi_member_components": len(multi),
            "singletons": len(ordered) - len(multi),
            "largest_component_size": len(ordered[0]) if ordered else 0,
            "cross_label_components": cross_lbl,
            "top_5_component_sizes": [len(m) for m in ordered[:5]],
        }
        return cids, csizes, stats

    cids_a, csizes_a, stats_a = assign_comp_ids(uf_a, "COMP_A")
    cids_b, csizes_b, stats_b = assign_comp_ids(uf_b, "COMP_B")
    out_df["stage3_component_id"] = cids_a
    out_df["stage3_component_size"] = csizes_a
    out_df["stage3_full_prov_component_id"] = cids_b
    out_df["stage3_full_prov_component_size"] = csizes_b

    # 3. Speaker Overlap Table (covering genuine human speakers + synthetic TTS presets separately)
    spk_stats: dict[str, dict] = {}

    def ensure_spk(sid: str, stype: str) -> dict:
        if sid not in spk_stats:
            spk_stats[sid] = {
                "speaker_id": sid,
                "speaker_id_type": stype,
                "real_clips": 0,
                "nv_clips": 0,
                "vc_target_clips": 0,
                "vc_source_clips": 0,
                "tts_acoustic_preset_clips": 0,
                "tts_text_origin_clips": 0,
                "fake_acoustic_human_clips": 0,
                "generators": set(),
                "corpora": set(),
                "real_indices": set(),
                "fake_acoustic_indices": set(),
            }
        return spk_stats[sid]

    for idx, r in out_df.iterrows():
        lbl = r["label"]
        gt = r["generator_type"]
        gen_tag = f"{gt}|{r['generator']}" if lbl == "fake" else "REAL"
        corp = r["corpus"]
        tgt_s, tgt_t = r["acoustic_target_speaker_id"], r["acoustic_target_speaker_type"]
        src_s, src_t = r["acoustic_source_speaker_id"], r["acoustic_source_speaker_type"]
        txt_s = r["text_source_speaker_id"]

        if lbl == "real" and tgt_t == "genuine_human":
            d = ensure_spk(tgt_s, "genuine_human")
            d["real_clips"] += 1
            d["real_indices"].add(idx)
            d["corpora"].add(corp)
            d["generators"].add("REAL")
        elif gt == "NV" and tgt_t == "genuine_human":
            d = ensure_spk(tgt_s, "genuine_human")
            d["nv_clips"] += 1
            d["fake_acoustic_indices"].add(idx)
            d["corpora"].add(corp)
            d["generators"].add(gen_tag)
        elif gt == "VC":
            if tgt_t == "genuine_human":
                dt = ensure_spk(tgt_s, "genuine_human")
                dt["vc_target_clips"] += 1
                dt["fake_acoustic_indices"].add(idx)
                dt["corpora"].add(corp)
                dt["generators"].add(gen_tag)
            if src_t == "genuine_human":
                ds = ensure_spk(src_s, "genuine_human")
                ds["vc_source_clips"] += 1
                ds["fake_acoustic_indices"].add(idx)
                ds["corpora"].add(corp)
                ds["generators"].add(gen_tag)
        elif gt == "TTS":
            dp = ensure_spk(tgt_s, "synthetic_preset")
            dp["tts_acoustic_preset_clips"] += 1
            dp["corpora"].add(corp)
            dp["generators"].add(gen_tag)
            if txt_s != "unavailable":
                dtxt = ensure_spk(txt_s, "genuine_human")
                dtxt["tts_text_origin_clips"] += 1
                dtxt["corpora"].add("BD(TTS_text)")
                dtxt["generators"].add(f"{gen_tag}(text)")

    spk_rows = []
    for sid, d in sorted(spk_stats.items()):
        n_fake_ac = len(d["fake_acoustic_indices"])
        n_real = d["real_clips"]
        n_vc_any = len(
            {
                idx
                for idx in d["fake_acoustic_indices"]
                if out_df.at[idx, "generator_type"] == "VC"
            }
        )
        recorded_fake_has = (d["nv_clips"] > 0) or (
            any(
                (out_df.at[i, "generator_type"] == "VC") and (out_df.at[i, "speaker_id"] == sid)
                for i in d["fake_acoustic_indices"]
            )
        )
        spk_rows.append({
            "speaker_id": sid,
            "speaker_id_type": d["speaker_id_type"],
            "real_clips": n_real,
            "nv_clips": d["nv_clips"],
            "vc_target_clips": d["vc_target_clips"],
            "vc_source_clips": d["vc_source_clips"],
            "vc_unique_clips_involved": n_vc_any,
            "tts_acoustic_preset_clips": d["tts_acoustic_preset_clips"],
            "tts_text_origin_clips": d["tts_text_origin_clips"],
            "fake_acoustic_human_clips": n_fake_ac,
            "overlap_real_and_recorded_fake_spk": (n_real > 0) and recorded_fake_has,
            "overlap_real_and_any_fake_acoustic_human": (n_real > 0) and (n_fake_ac > 0),
            "overlap_real_and_vc_target": (n_real > 0) and (d["vc_target_clips"] > 0),
            "overlap_real_and_vc_source": (n_real > 0) and (d["vc_source_clips"] > 0),
            "overlap_real_and_tts_text_origin": (n_real > 0) and (d["tts_text_origin_clips"] > 0),
            "distinct_generator_count": len(d["generators"]),
            "corpora": "|".join(sorted(d["corpora"])),
            "generators": "|".join(sorted(d["generators"])),
        })

    spk_df = pd.DataFrame(spk_rows)
    spk_csv = manifests_dir / "speechfake_stage3_speaker_overlap.csv"
    spk_df.to_csv(spk_csv, index=False)

    # 4. Canonical Utterance Overlap Table (>=2 clips per true_canonical_utterance_id)
    utt_rows = []
    for uid, grp in out_df.groupby("true_canonical_utterance_id"):
        if uid in NON_CANONICAL_ANOMALIES or len(grp) < 2:
            continue
        lbls = sorted(set(grp["label"]))
        streams = sorted({f"{r['label']}|{r['generator_type']}|{r['generator']}" for _, r in grp.iterrows()})
        ndgs = sorted({x for x in grp["near_duplicate_group_id"] if x != "singleton"})
        spk_set = sorted({s for hs in grp["involved_human_speakers"] if hs != "unavailable" for s in hs.split("|")})
        utt_rows.append({
            "true_canonical_utterance_id": uid,
            "clip_count": int(len(grp)),
            "real_count": int((grp["label"] == "real").sum()),
            "fake_count": int((grp["label"] == "fake").sum()),
            "is_cross_label_real_fake": len(lbls) > 1,
            "distinct_stream_count": len(streams),
            "has_seedvc": bool((grp["generator"] == "SeedVC").any()),
            "has_nv_gen_normalized": bool((grp["true_canonical_utterance_id"] != grp["canonical_utterance_id"]).any()),
            "step2_ndg_ids": "|".join(ndgs) if ndgs else "NONE_MISSED_BY_STEP2",
            "step2_ndg_count": len(ndgs),
            "involved_human_speakers": "|".join(spk_set) if spk_set else "unavailable",
            "streams": "|".join(streams),
        })
    utt_df = pd.DataFrame(utt_rows).sort_values(["clip_count", "true_canonical_utterance_id"], ascending=[False, True])
    utt_csv = manifests_dir / "speechfake_stage3_utterance_overlap.csv"
    utt_df.to_csv(utt_csv, index=False)

    # 5. Cross-Label & Cross-Generator Overlap Matrix
    def stream_name(r) -> str:
        if r["label"] == "real":
            return f"REAL|{r['corpus']}"
        return f"FAKE|{r['generator_type']}|{r['generator']}"

    out_df["stream_name"] = [stream_name(r) for _, r in out_df.iterrows()]
    all_streams = sorted(out_df["stream_name"].unique())
    stream_to_utts = {
        s: set(g.loc[~g["true_canonical_utterance_id"].isin(NON_CANONICAL_ANOMALIES), "true_canonical_utterance_id"])
        for s, g in out_df.groupby("stream_name")
    }
    stream_to_spks = {
        s: {sp for hs in g["involved_human_speakers"] if hs != "unavailable" for sp in hs.split("|")}
        for s, g in out_df.groupby("stream_name")
    }
    cross_rows = []
    for i, s1 in enumerate(all_streams):
        for s2 in all_streams[i + 1 :]:
            u_ov = len(stream_to_utts[s1] & stream_to_utts[s2])
            sp_ov = len(stream_to_spks[s1] & stream_to_spks[s2])
            if u_ov > 0 or sp_ov > 0:
                cross_rows.append({
                    "stream_a": s1,
                    "stream_b": s2,
                    "is_cross_label": s1.split("|")[0] != s2.split("|")[0],
                    "shared_true_canonical_utterances": u_ov,
                    "shared_involved_human_speakers": sp_ov,
                })
    cross_df = pd.DataFrame(cross_rows).sort_values(
        ["is_cross_label", "shared_true_canonical_utterances", "shared_involved_human_speakers"],
        ascending=[False, False, False],
    )
    cross_csv = manifests_dir / "speechfake_stage3_cross_generator_overlap.csv"
    cross_df.to_csv(cross_csv, index=False)

    # 6. Uncertainty Flags Table
    uflags = []
    for idx, r in out_df.iterrows():
        reasons = []
        if r["corpus"] == "CommonVoice":
            reasons.append("commonvoice_speaker_id_unavailable")
        if r["generator"] == "SeedVC":
            reasons.append("seedvc_source_cv_speaker_unavailable_target_is_LT0103")
        if str(r["exact_dup_conflict_flag"]).lower() == "true":
            reasons.append(f"step2_exact_dup_nv_conflict:{r['exact_dup_group_id']}")
        if r["provenance_anomaly_flag"]:
            reasons.append(r["provenance_anomaly_flag"])
        if r["vc_cross_speaker_conversion"]:
            reasons.append("vc_dual_speaker_source_differs_from_target")
        if reasons:
            uflags.append({
                "csv_rel_path": r["csv_rel_path"],
                "label": r["label"],
                "corpus": r["corpus"],
                "generator_type": r["generator_type"],
                "generator": r["generator"],
                "recorded_speaker_id": r["speaker_id"],
                "acoustic_target_speaker_id": r["acoustic_target_speaker_id"],
                "acoustic_source_speaker_id": r["acoustic_source_speaker_id"],
                "true_canonical_utterance_id": r["true_canonical_utterance_id"],
                "uncertainty_flags": "|".join(reasons),
            })
    uflags_df = pd.DataFrame(uflags)
    uflags_csv = manifests_dir / "speechfake_stage3_uncertainty_flags.csv"
    uflags_df.to_csv(uflags_csv, index=False)

    overlap_manifest_csv = manifests_dir / "speechfake_stage3_overlap_manifest.csv"
    out_df.to_csv(overlap_manifest_csv, index=False)

    # 7. Compile JSON summary report
    human_spks = spk_df[spk_df["speaker_id_type"] == "genuine_human"]
    preset_spks = spk_df[spk_df["speaker_id_type"] == "synthetic_preset"]
    seedvc_rows = out_df[out_df["generator"] == "SeedVC"]
    real_cv_utts = set(out_df[out_df["corpus"] == "CommonVoice"]["true_canonical_utterance_id"])
    non_seedvc_utts = set(out_df[out_df["generator"] != "SeedVC"]["true_canonical_utterance_id"])

    seedvc_in_real_cv = sorted(set(seedvc_rows["true_canonical_utterance_id"]) & real_cv_utts)
    seedvc_in_other = sorted(set(seedvc_rows["true_canonical_utterance_id"]) & non_seedvc_utts)

    step2_multi_utts = int((out_df["canonical_utterance_id"].value_counts() > 1).sum())
    true_multi_utts = int(len(utt_df))
    missed_by_step2 = int((utt_df["step2_ndg_count"] == 0).sum()) if len(utt_df) else 0
    cross_lbl_true_utts = int(utt_df["is_cross_label_real_fake"].sum()) if len(utt_df) else 0

    real_human_rows_cov = int((out_df.loc[out_df["label"] == "real", "involved_human_speakers"] != "unavailable").sum())
    fake_human_rows_cov = int((out_df.loc[out_df["label"] == "fake", "involved_human_speakers"] != "unavailable").sum())

    report = {
        "stage": "Stage 3 — SpeechFake Speaker, SeedVC, Utterance & Cross-Generator Overlap Audit",
        "status": "read_only_audit_complete_waiting_for_stage4_approval",
        "source_manifest": str(v2_path),
        "preserved_duration_report": str(dur_report_path),
        "total_clips": int(len(out_df)),
        "label_counts": out_df["label"].value_counts().to_dict(),
        "voice_role_counts": out_df["voice_role"].value_counts().to_dict(),
        "speaker_identity_distinction": {
            "unique_genuine_human_speakers_total": int(len(human_spks)),
            "unique_synthetic_tts_presets_total": int(len(preset_spks)),
            "tts_presets_shared_across_multiple_generators": preset_spks[preset_spks["distinct_generator_count"] > 1][
                ["speaker_id", "tts_acoustic_preset_clips", "generators"]
            ].to_dict(orient="records"),
            "real_clips_with_known_human_speaker": real_human_rows_cov,
            "real_clips_speaker_unavailable_commonvoice": int((out_df["corpus"] == "CommonVoice").sum()),
            "fake_clips_with_known_involved_human_speaker": fake_human_rows_cov,
            "fake_tts_clips_with_text_source_human_speaker": int(
                ((out_df["generator_type"] == "TTS") & (out_df["text_source_speaker_id"] != "unavailable")).sum()
            ),
        },
        "speaker_overlap_across_real_and_fake": {
            "real_and_recorded_fake_speaker_id_only": int(human_spks["overlap_real_and_recorded_fake_spk"].sum()),
            "real_and_any_fake_acoustic_human_speaker": int(human_spks["overlap_real_and_any_fake_acoustic_human"].sum()),
            "hidden_vc_source_or_stargan_target_speakers_missed_by_naive_check": int(
                human_spks["overlap_real_and_any_fake_acoustic_human"].sum()
                - human_spks["overlap_real_and_recorded_fake_spk"].sum()
            ),
            "real_and_nv_speaker_overlap": int(((human_spks["real_clips"] > 0) & (human_spks["nv_clips"] > 0)).sum()),
            "real_and_vc_target_speaker_overlap": int(human_spks["overlap_real_and_vc_target"].sum()),
            "real_and_vc_source_speaker_overlap": int(human_spks["overlap_real_and_vc_source"].sum()),
            "real_and_tts_text_origin_speaker_overlap": int(human_spks["overlap_real_and_tts_text_origin"].sum()),
            "vc_cross_speaker_clips_where_source_ne_target": int(out_df["vc_cross_speaker_conversion"].sum()),
        },
        "seedvc_source_and_target_audit": {
            "seedvc_total_clips": int(len(seedvc_rows)),
            "unique_target_speakers": seedvc_rows["acoustic_target_speaker_id"].value_counts().to_dict(),
            "unique_target_ref_utterances": seedvc_rows["target_ref_utterance_id"].value_counts().to_dict(),
            "source_corpus": "CommonVoice (common_voice_en_*)",
            "unique_source_utterances": int(seedvc_rows["true_canonical_utterance_id"].nunique()),
            "source_speaker_ids_available": 0,
            "source_speaker_ids_unavailable": int(len(seedvc_rows)),
            "seedvc_source_utterances_also_in_real_commonvoice_40k": int(len(seedvc_in_real_cv)),
            "seedvc_source_utterances_also_in_any_other_stream": int(len(seedvc_in_other)),
            "seedvc_target_ref_utterance_present_in_40k": bool(
                set(seedvc_rows["target_ref_utterance_id"]) & set(out_df["true_canonical_utterance_id"])
            ),
            "seedvc_shared_with_real_cv_step2_ndg_coverage": int(
                (seedvc_rows["true_canonical_utterance_id"].isin(seedvc_in_real_cv) & (seedvc_rows["near_duplicate_group_size"].astype(int) > 1)).sum()
            ),
        },
        "canonical_utterance_and_step2_ndg_reconciliation": {
            "rows_updated_by_true_canonical_normalization": int(
                (out_df["true_canonical_utterance_id"] != out_df["canonical_utterance_id"]).sum()
            ),
            "rows_updated_by_stream": (
                out_df[out_df["true_canonical_utterance_id"] != out_df["canonical_utterance_id"]]
                .groupby(["generator_type", "generator"])
                .size()
                .to_dict()
            ),
            "step2_canonical_multi_member_groups": step2_multi_utts,
            "stage3_true_canonical_multi_member_groups": true_multi_utts,
            "step2_ndg_groups_total": int(out_df.loc[out_df["near_duplicate_group_id"] != "singleton", "near_duplicate_group_id"].nunique()),
            "stage3_utterance_groups_missed_by_step2_ndg": missed_by_step2,
            "stage3_cross_label_real_fake_utterance_groups": cross_lbl_true_utts,
            "vc_unique_target_ref_utterances_zero_shot": int(
                out_df.loc[out_df["generator"].isin(["CosyVoice", "FishSpeech", "GPTSoVITS", "OpenVoice", "OpenVoiceTTS"]) & (out_df["generator_type"] == "VC"), "target_ref_utterance_id"].nunique()
            ),
            "vc_target_ref_utterance_cross_links": int(ref_cross_links),
        },
        "cross_generator_overlap_summary": {
            "total_overlapping_stream_pairs": int(len(cross_df)),
            "cross_label_stream_pairs_with_shared_utterance": int(
                ((cross_df["is_cross_label"]) & (cross_df["shared_true_canonical_utterances"] > 0)).sum()
            ) if len(cross_df) else 0,
            "cross_label_stream_pairs_with_shared_human_speaker": int(
                ((cross_df["is_cross_label"]) & (cross_df["shared_involved_human_speakers"] > 0)).sum()
            ) if len(cross_df) else 0,
            "fake_fake_stream_pairs_with_shared_utterance": int(
                ((~cross_df["is_cross_label"]) & (cross_df["shared_true_canonical_utterances"] > 0)).sum()
            ) if len(cross_df) else 0,
            "top_10_cross_label_utterance_overlaps": cross_df[cross_df["is_cross_label"]].head(10).to_dict(orient="records"),
            "top_10_fake_fake_utterance_overlaps": cross_df[~cross_df["is_cross_label"]].head(10).to_dict(orient="records"),
        },
        "split_readiness_connected_components": {
            "graph_a_acoustic_human_speakers_and_utterances": stats_a,
            "graph_b_including_tts_text_origin_speakers": stats_b,
            "tts_text_speaker_links_added_in_graph_b": int(tts_text_spk_links),
        },
        "uncertainty_flags_summary": {
            "commonvoice_real_unavailable_speaker_id": int((out_df["corpus"] == "CommonVoice").sum()),
            "seedvc_unavailable_source_speaker_id": int(len(seedvc_rows)),
            "seedvc_unlinked_commonvoice_utterances": int(len(seedvc_rows) - len(seedvc_in_real_cv)),
            "step2_exact_dup_nv_conflict_rows": int((out_df["exact_dup_conflict_flag"].astype(str).str.lower() == "true").sum()),
            "provenance_anomaly_rows": out_df.loc[
                out_df["provenance_anomaly_flag"] != "",
                ["csv_rel_path", "generator_type", "generator", "speaker_id", "provenance_anomaly_flag"],
            ].to_dict(orient="records"),
        },
        "outputs": {
            "stage3_overlap_manifest_csv": str(overlap_manifest_csv),
            "stage3_speaker_overlap_csv": str(spk_csv),
            "stage3_utterance_overlap_csv": str(utt_csv),
            "stage3_cross_generator_overlap_csv": str(cross_csv),
            "stage3_uncertainty_flags_csv": str(uflags_csv),
        },
    }
    report["canonical_utterance_and_step2_ndg_reconciliation"]["rows_updated_by_stream"] = {
        f"{k[0]}|{k[1]}": int(v)
        for k, v in report["canonical_utterance_and_step2_ndg_reconciliation"]["rows_updated_by_stream"].items()
    }

    report_path = manifests_dir / "speechfake_stage3_overlap_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        f"Stage 3 overlap audit complete: genuine_human_speakers={len(human_spks)}, "
        f"real_vs_any_fake_acoustic_overlap={report['speaker_overlap_across_real_and_fake']['real_and_any_fake_acoustic_human_speaker']}, "
        f"true_canonical_multi_utts={true_multi_utts} (missed_by_step2={missed_by_step2}), "
        f"seedvc_in_real_cv={len(seedvc_in_real_cv)}"
    )
    logger.info(f"Report written -> {report_path}")
    logger.info(f"Log saved to -> {log_path}")


if __name__ == "__main__":
    main()
