"""SpeechFake Cleaning Step 2: Exact Duplicate Exclusion (SHA-256 + PCM) and Near-Duplicate Grouping."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

CV_STEM_RE = re.compile(r"(common_voice_en_\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SpeechFake Step 2: Exact duplicate exclusion and near-duplicate grouping.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    return parser.parse_args()


def canonical_utterance_id(utt_stem: str) -> str:
    """Normalize SeedVC embedded CommonVoice stems (e.g. ..._common_voice_en_123 -> common_voice_en_123)."""
    m = CV_STEM_RE.search(utt_stem)
    if m:
        return m.group(1)
    return utt_stem


def compute_hashes_and_features(wav_path: Path) -> tuple[str, str, float, np.ndarray | None, np.ndarray | None]:
    """Compute raw WAV-byte SHA-256, decoded PCM-16 SHA-256, duration, and dual acoustic fingerprints."""
    wav_bytes = wav_path.read_bytes()
    wav_sha256 = hashlib.sha256(wav_bytes).hexdigest()

    data, sr = sf.read(wav_path, dtype="int16", always_2d=True)
    mono_i16 = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1).astype(np.int16)
    pcm_sha256 = hashlib.sha256(mono_i16.tobytes()).hexdigest()

    mono = mono_i16.astype(np.float32) / 32768.0
    n = len(mono)
    dur = float(n / sr) if sr > 0 else 0.0
    if n < 32 or sr <= 0:
        return wav_sha256, pcm_sha256, dur, None, None

    # Feature 1: 16-bin temporal RMS envelope + 16-bin linear FFT magnitude (32-dim)
    bins = np.array_split(mono, 16)
    env = np.array([np.sqrt(np.mean(b ** 2)) + 1e-9 for b in bins], dtype=np.float32)
    env /= (np.linalg.norm(env) + 1e-9)

    seg = mono[: min(n, sr * 4)]
    spec = np.abs(np.fft.rfft(seg, n=1024))
    sbins = np.array_split(spec[:512], 16)
    sp = np.array([np.mean(b) for b in sbins], dtype=np.float32)
    sp /= (np.linalg.norm(sp) + 1e-9)

    vec_env_spec = np.concatenate([env, sp])
    vec_env_spec /= (np.linalg.norm(vec_env_spec) + 1e-9)

    # Feature 2: 24-band log-magnitude spectral shape (mean-centered cosine for timbre validation)
    freqs = np.fft.rfftfreq(1024, 1.0 / sr)
    edges = np.geomspace(80.0, sr / 2.0, 25)
    bands = np.zeros(24, dtype=np.float32)
    for b_i in range(24):
        mask = (freqs >= edges[b_i]) & (freqs < edges[b_i + 1])
        bands[b_i] = float(np.log1p(np.mean(spec[mask]))) if np.any(mask) else 0.0
    bands = bands - np.mean(bands)
    vec_logspec = bands / (np.linalg.norm(bands) + 1e-9)

    return wav_sha256, pcm_sha256, dur, vec_env_spec, vec_logspec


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


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_step2_dedup", cfg["paths"]["logs_dir"])

    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    step1_path = manifests_dir / "speechfake_step1_manifest.csv"
    df = pd.read_csv(step1_path, keep_default_na=False)
    logger.info(f"Loaded {len(df):,} Step 1 rows from {step1_path}")

    # 1. Compute WAV-byte SHA-256, decoded PCM SHA-256, and dual acoustic fingerprints
    wav_hashes = []
    pcm_hashes = []
    durs = []
    env_specs: list[np.ndarray | None] = []
    log_specs: list[np.ndarray | None] = []

    for p_str in tqdm(df["path"], desc="Step 2 Hash + Fingerprint"):
        wh, ph, dur, v1, v2 = compute_hashes_and_features(Path(p_str))
        wav_hashes.append(wh)
        pcm_hashes.append(ph)
        durs.append(dur)
        env_specs.append(v1)
        log_specs.append(v2)

    df["wav_sha256"] = wav_hashes
    df["pcm_sha256"] = pcm_hashes
    df["measured_duration"] = [round(d, 4) for d in durs]
    df["canonical_utterance_id"] = df["utterance_stem"].apply(canonical_utterance_id)

    # 2. Exact Duplicate Detection & Provenance/Label Conflict Check
    pcm_groups: dict[str, list[int]] = defaultdict(list)
    for idx, ph in enumerate(pcm_hashes):
        pcm_groups[ph].append(idx)

    wav_groups: dict[str, list[int]] = defaultdict(list)
    for idx, wh in enumerate(wav_hashes):
        wav_groups[wh].append(idx)

    dup_pcm_groups = {h: idxs for h, idxs in pcm_groups.items() if len(idxs) > 1}
    dup_wav_groups = {h: idxs for h, idxs in wav_groups.items() if len(idxs) > 1}
    logger.info(
        f"Exact duplicate groups: wav_sha256={len(dup_wav_groups)}, pcm_sha256={len(dup_pcm_groups)}"
    )

    keep_mask = np.ones(len(df), dtype=bool)
    excluded_records = []
    conflict_groups_report = []
    clean_groups_report = []
    exact_group_labels = [""] * len(df)
    exact_conflict_flags = np.zeros(len(df), dtype=bool)

    for g_num, (ph, idxs) in enumerate(sorted(dup_pcm_groups.items(), key=lambda kv: kv[1][0]), 1):
        gid = f"EDG_{g_num:04d}"
        sub = df.iloc[idxs]
        labels_set = set(sub["label"])
        prov_set = set(zip(sub["corpus"], sub["generator"], sub["generator_type"]))

        for i in idxs:
            exact_group_labels[i] = gid

        if len(labels_set) > 1 or len(prov_set) > 1:
            # Conflict in label or source/generator provenance -> DO NOT remove automatically; flag for manual review!
            for i in idxs:
                exact_conflict_flags[i] = True
            conflict_groups_report.append({
                "exact_dup_group_id": gid,
                "pcm_sha256": ph,
                "wav_sha256_unique": len(set(sub["wav_sha256"])),
                "member_count": len(idxs),
                "labels": sorted(labels_set),
                "provenances": [f"{c}|{g}|{gt}" for c, g, gt in sorted(prov_set)],
                "members": sub["csv_rel_path"].tolist(),
                "action": "flagged_for_manual_review_none_removed",
            })
            continue

        # Clean same-label, same-provenance exact duplicates -> keep 1 deterministic representative, exclude extras
        ordered_idxs = sorted(idxs, key=lambda i: (bool(df.at[i, "is_refill"]), str(df.at[i, "csv_rel_path"])))
        keeper_idx = ordered_idxs[0]
        keeper_id = str(df.at[keeper_idx, "csv_rel_path"])

        clean_groups_report.append({
            "exact_dup_group_id": gid,
            "pcm_sha256": ph,
            "label": str(df.at[keeper_idx, "label"]),
            "corpus": str(df.at[keeper_idx, "corpus"]),
            "generator": str(df.at[keeper_idx, "generator"]),
            "generator_type": str(df.at[keeper_idx, "generator_type"]),
            "member_count": len(idxs),
            "kept_id": keeper_id,
            "excluded_ids": [str(df.at[i, "csv_rel_path"]) for i in ordered_idxs[1:]],
        })

        for ex_idx in ordered_idxs[1:]:
            keep_mask[ex_idx] = False
            row = df.iloc[ex_idx]
            excluded_records.append({
                "exact_dup_group_id": gid,
                "csv_rel_path": row["csv_rel_path"],
                "path": row["path"],
                "raw_path": row["raw_path"],
                "wav_sha256": row["wav_sha256"],
                "pcm_sha256": row["pcm_sha256"],
                "kept_representative_id": keeper_id,
                "label": row["label"],
                "corpus": row["corpus"],
                "generator": row["generator"],
                "generator_type": row["generator_type"],
                "speaker_id": row["speaker_id"],
                "utterance_stem": row["utterance_stem"],
                "is_refill": row["is_refill"],
                "exclusion_reason": "exact_pcm_and_wav_duplicate_same_label_and_provenance",
            })

    df["exact_dup_group_id"] = exact_group_labels
    df["exact_dup_conflict_flag"] = exact_conflict_flags

    # Append processing history on keepers
    kept_df = df[keep_mask].copy().reset_index(drop=True)
    kept_indices_orig = np.where(keep_mask)[0]
    kept_env = [env_specs[i] for i in kept_indices_orig]
    kept_log = [log_specs[i] for i in kept_indices_orig]

    kept_df["processing_history"] = np.where(
        kept_df["exact_dup_group_id"] != "",
        np.where(
            kept_df["exact_dup_conflict_flag"],
            kept_df["processing_history"] + "|step2_exact_dup_conflict_flagged",
            kept_df["processing_history"] + "|step2_exact_dup_keeper",
        ),
        kept_df["processing_history"],
    )

    excluded_df = pd.DataFrame(excluded_records)
    excluded_path = manifests_dir / "speechfake_step2_excluded_duplicates.csv"
    excluded_df.to_csv(excluded_path, index=False)

    # 3. Near-Duplicate Detection & Grouping on Retained Clips (DO NOT DELETE)
    uf = UnionFind(len(kept_df))
    pair_evidence = []
    seen_pairs: set[tuple[int, int]] = set()

    def evaluate_pair(i: int, j: int, reason: str) -> None:
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in seen_pairs:
            return
        v1_a, v1_b = kept_env[a], kept_env[b]
        v2_a, v2_b = kept_log[a], kept_log[b]
        d_a, d_b = float(kept_df.at[a, "measured_duration"]), float(kept_df.at[b, "measured_duration"])
        rel_dur = abs(d_a - d_b) / max(d_a, d_b, 1e-6)
        cos_env = float(np.dot(v1_a, v1_b)) if (v1_a is not None and v1_b is not None) else 0.0
        cos_log = float(np.dot(v2_a, v2_b)) if (v2_a is not None and v2_b is not None) else 0.0
        validated_acoustic = (cos_env > 0.995) and (cos_log > 0.970) and (rel_dur < 0.05)

        if reason == "shared_source_utterance" or validated_acoustic:
            seen_pairs.add((a, b))
            uf.union(a, b)
            link_type = (
                "shared_utterance+validated_acoustic"
                if (reason == "shared_source_utterance" and validated_acoustic)
                else reason
            )
            pair_evidence.append({
                "id_a": kept_df.at[a, "csv_rel_path"],
                "id_b": kept_df.at[b, "csv_rel_path"],
                "label_a": kept_df.at[a, "label"],
                "label_b": kept_df.at[b, "label"],
                "corpus_a": kept_df.at[a, "corpus"],
                "corpus_b": kept_df.at[b, "corpus"],
                "generator_a": kept_df.at[a, "generator"],
                "generator_b": kept_df.at[b, "generator"],
                "generator_type_a": kept_df.at[a, "generator_type"],
                "generator_type_b": kept_df.at[b, "generator_type"],
                "canonical_utt_a": kept_df.at[a, "canonical_utterance_id"],
                "canonical_utt_b": kept_df.at[b, "canonical_utterance_id"],
                "duration_a": d_a,
                "duration_b": d_b,
                "rel_dur_diff": round(rel_dur, 4),
                "cos_env_spec": round(cos_env, 5),
                "cos_log_mel": round(cos_log, 5),
                "validated_acoustic_match": validated_acoustic,
                "link_type": link_type,
            })

    # 3A. Link by canonical source utterance ID (shared utterances & cross-label real/fake pairs)
    utt_groups: dict[str, list[int]] = defaultdict(list)
    for idx, u in enumerate(kept_df["canonical_utterance_id"]):
        utt_groups[u].append(idx)
    for u, idxs in utt_groups.items():
        if len(idxs) < 2:
            continue
        for pos_i in range(len(idxs)):
            for pos_j in range(pos_i + 1, len(idxs)):
                evaluate_pair(idxs[pos_i], idxs[pos_j], "shared_source_utterance")

    # 3B. Also check non-stem acoustic candidates within duration buckets (50 ms bin) + coarse quantized spectrum
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for idx in range(len(kept_df)):
        v1 = kept_env[idx]
        if v1 is None:
            continue
        d_bin = int(round(float(kept_df.at[idx, "measured_duration"]) * 20.0))  # 50 ms bins
        # Coarse 2-band spectral energy index from env_spec[16:20] and [20:24]
        b1 = int(round(float(np.mean(v1[16:20])) * 20.0))
        b2 = int(round(float(np.mean(v1[20:24])) * 20.0))
        for db in (d_bin - 1, d_bin, d_bin + 1):
            buckets[(db, b1, b2)].append(idx)

    # Only inspect candidate pairs that share bucket and aren't too huge
    checked_candidates = 0
    for bkey, idxs in buckets.items():
        if len(idxs) < 2 or len(idxs) > 80:
            continue
        for p_i in range(len(idxs)):
            i = idxs[p_i]
            v1_i = kept_env[i]
            for p_j in range(p_i + 1, len(idxs)):
                j = idxs[p_j]
                if kept_df.at[i, "canonical_utterance_id"] == kept_df.at[j, "canonical_utterance_id"]:
                    continue
                v1_j = kept_env[j]
                if float(np.dot(v1_i, v1_j)) > 0.995:
                    checked_candidates += 1
                    evaluate_pair(i, j, "validated_acoustic_cross_stem")

    # Assign near_duplicate_group_id for all multi-member components
    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(kept_df)):
        comp_members[uf.find(idx)].append(idx)

    nd_group_ids = ["singleton"] * len(kept_df)
    nd_group_sizes = [1] * len(kept_df)
    multi_comps = [sorted(m) for m in comp_members.values() if len(m) > 1]
    multi_comps.sort(key=lambda m: m[0])

    for g_idx, members in enumerate(multi_comps, 1):
        gid = f"NDG_{g_idx:05d}"
        sz = len(members)
        for m in members:
            nd_group_ids[m] = gid
            nd_group_sizes[m] = sz

    kept_df["near_duplicate_group_id"] = nd_group_ids
    kept_df["near_duplicate_group_size"] = nd_group_sizes

    step2_manifest_path = manifests_dir / "speechfake_step2_manifest.csv"
    kept_df.to_csv(step2_manifest_path, index=False)

    near_pairs_df = pd.DataFrame(pair_evidence)
    near_pairs_path = manifests_dir / "speechfake_step2_near_duplicates.csv"
    near_pairs_df.to_csv(near_pairs_path, index=False)

    # 4. Generate Separate Exact-Duplicate and Near-Duplicate Reports
    exact_report = {
        "step": "Step 2 - Exact Duplicates",
        "step1_input_rows": int(len(df)),
        "step2_retained_rows": int(len(kept_df)),
        "excluded_exact_duplicate_rows": int(len(excluded_df)),
        "wav_sha256_duplicate_groups": int(len(dup_wav_groups)),
        "pcm_sha256_duplicate_groups": int(len(dup_pcm_groups)),
        "clean_deduplicated_groups": int(len(clean_groups_report)),
        "conflict_groups_flagged_for_manual_review": int(len(conflict_groups_report)),
        "retained_by_label": kept_df["label"].value_counts().to_dict(),
        "excluded_by_label": excluded_df["label"].value_counts().to_dict() if len(excluded_df) else {},
        "excluded_by_corpus": excluded_df["corpus"].value_counts().to_dict() if len(excluded_df) else {},
        "excluded_by_generator": (
            excluded_df.groupby(["generator_type", "generator"]).size().to_dict() if len(excluded_df) else {}
        ),
        "conflict_groups": conflict_groups_report,
        "clean_groups": clean_groups_report,
    }
    exact_report["excluded_by_generator"] = {
        f"{k[0]}|{k[1]}": int(v) for k, v in exact_report["excluded_by_generator"].items()
    }
    exact_report_path = manifests_dir / "speechfake_step2_exact_duplicates_report.json"
    exact_report_path.write_text(json.dumps(exact_report, indent=2), encoding="utf-8")

    # Near-duplicate stats
    grouped_rows = kept_df[kept_df["near_duplicate_group_size"] > 1]
    cross_label_groups = sum(
        1 for members in multi_comps if len({kept_df.at[m, "label"] for m in members}) > 1
    )
    near_report = {
        "step": "Step 2 - Near-Duplicates & Shared Utterances (Grouped, Not Deleted)",
        "retained_rows": int(len(kept_df)),
        "multi_member_near_dup_groups": int(len(multi_comps)),
        "rows_in_multi_member_groups": int(len(grouped_rows)),
        "cross_label_real_fake_groups_preserved": int(cross_label_groups),
        "total_pair_links": int(len(near_pairs_df)),
        "pair_counts_by_link_type": near_pairs_df["link_type"].value_counts().to_dict() if len(near_pairs_df) else {},
        "validated_acoustic_pairs_total": int(near_pairs_df["validated_acoustic_match"].sum()) if len(near_pairs_df) else 0,
        "cross_stem_candidates_checked": int(checked_candidates),
        "grouped_rows_by_label": grouped_rows["label"].value_counts().to_dict(),
        "grouped_rows_by_corpus": grouped_rows["corpus"].value_counts().to_dict(),
        "grouped_rows_by_generator_stream": {
            f"{k[0]}|{k[1]}": int(v)
            for k, v in grouped_rows.groupby(["generator_type", "generator"]).size().items()
        },
        "retained_by_generator_stream": {
            f"{k[0]}|{k[1]}": int(v)
            for k, v in kept_df.groupby(["generator_type", "generator"]).size().items()
        },
    }
    near_report_path = manifests_dir / "speechfake_step2_near_duplicates_report.json"
    near_report_path.write_text(json.dumps(near_report, indent=2), encoding="utf-8")

    logger.info(
        f"Step 2 complete: input={len(df):,}, excluded_exact_dups={len(excluded_df):,}, "
        f"conflict_groups_flagged={len(conflict_groups_report)}, retained={len(kept_df):,} "
        f"(near_dup_groups={len(multi_comps):,}, cross_label_groups_preserved={cross_label_groups:,})"
    )
    logger.info(f"Outputs: {step2_manifest_path}, {excluded_path}, {exact_report_path}, {near_report_path}")
    logger.info(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
