"""SpeechFake Step 2 Corrective Task: Refill 64 excluded exact-duplicate FAKE clips into Step 2 v2 manifest."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger
from scripts.speechfake_step1_qc import (
    ARCHIVES,
    LABEL_MAP,
    classify_speaker_id,
    evaluate_and_normalize,
    extract_utterance_stem,
    fetch_zip_member,
    index_needed_entries,
)
from scripts.speechfake_step2_dedup import (
    UnionFind,
    canonical_utterance_id,
    compute_hashes_and_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refill 64 excluded Step 2 FAKE duplicates into speechfake_step2_v2_manifest.csv.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--workers", type=int, default=10, help="Concurrent download threads")
    return parser.parse_args()


def write_new_wav(dest: Path, mono: np.ndarray, sr: int) -> None:
    if dest.exists() and dest.stat().st_size > 44:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".wav.part")
    sf.write(tmp, mono, sr, format="WAV", subtype="PCM_16")
    tmp.replace(dest)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    logger, log_path = setup_logger("speechfake_step2_refill", cfg["paths"]["logs_dir"])

    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    proc_base = resolve_path(cfg["paths"]["processed_data_dir"])
    manifests_dir = resolve_path(cfg["paths"]["manifests_dir"])
    meta_dir = raw_dir / "speechfake_metadata" / "extracted" / "metadata"
    cd_cache = raw_dir / "speechfake_metadata" / "cd_cache"

    # Dedicated folders so existing raw and processed audio are untouched
    refill_raw_dir = raw_dir / "speechfake_40k_step2_refill"
    refill_proc_dir = proc_base / "speechfake_step2_refill"
    refill_raw_dir.mkdir(parents=True, exist_ok=True)
    refill_proc_dir.mkdir(parents=True, exist_ok=True)

    # Load preserved Step 2 files and Step 1 source_csv mapping
    step1_df = pd.read_csv(manifests_dir / "speechfake_step1_manifest.csv", keep_default_na=False)
    stream_to_csv = (
        step1_df[["corpus", "generator_type", "generator", "source_csv"]]
        .drop_duplicates()
        .set_index(["corpus", "generator_type", "generator"])["source_csv"]
        .to_dict()
    )
    step2_df = pd.read_csv(manifests_dir / "speechfake_step2_manifest.csv", keep_default_na=False)
    excl_df = pd.read_csv(manifests_dir / "speechfake_step2_excluded_duplicates.csv", keep_default_na=False)
    step1_dropped = pd.read_csv(manifests_dir / "speechfake_step1_dropped.csv", keep_default_na=False)
    orig_sel = pd.read_csv(manifests_dir / "speechfake_selected_ids.csv", keep_default_na=False)

    # Identify exact streams and quotas to refill
    excl_df["source_csv"] = [
        stream_to_csv[(r.corpus, r.generator_type, r.generator)] for r in excl_df.itertuples()
    ]
    deficits = excl_df["source_csv"].value_counts().to_dict()
    logger.info(f"Step 2 excluded deficits by source_csv: {deficits} (total={sum(deficits.values())})")

    # Build exhaustive set of already-used / previously inspected IDs
    step1_refill_raw = raw_dir / "speechfake_40k_refill"
    seen_files = (
        set(orig_sel["file"])
        | set(step2_df["csv_rel_path"])
        | set(excl_df["csv_rel_path"])
        | set(step1_dropped["csv_rel_path"])
    )
    if step1_refill_raw.exists():
        for wf in step1_refill_raw.rglob("*.wav"):
            seen_files.add(wf.relative_to(step1_refill_raw).as_posix())

    existing_wav_hashes = set(step2_df["wav_sha256"])
    existing_pcm_hashes = set(step2_df["pcm_sha256"])

    # Gather unused candidates from each deficit stream (3.5x buffer + 20)
    candidate_rows = []
    for idx, (source_csv, need) in enumerate(sorted(deficits.items())):
        full_df = pd.read_csv(meta_dir / source_csv)
        en = full_df[full_df["language"].astype(str).str.strip().str.lower() == "en"].copy()
        en = en[~en["file"].isin(seen_files)].sort_values("file").reset_index(drop=True)
        shuf = en.sample(frac=1.0, random_state=seed + 2000 + idx).reset_index(drop=True)
        n_pick = min(len(shuf), int(need * 3.5) + 20)
        logger.info(f"Stream {source_csv}: need={need}, unused_pool={len(en):,}, fetching={n_pick}")
        for r in shuf.head(n_pick).to_dict(orient="records"):
            r["source_csv"] = source_csv
            candidate_rows.append(r)

    # Index candidates in BD Central Directory
    cd_path = cd_cache / "BD.cd.bin"
    needed_names = {r["file"] for r in candidate_rows}
    entry_map = index_needed_entries(cd_path, needed_names)
    logger.info(f"Matched {len(entry_map)}/{len(needed_names)} candidate paths in BD.cd.bin")

    def fetch_one(row: dict) -> dict | None:
        rel_csv = row["file"]
        entry = entry_map.get(rel_csv)
        if entry is None:
            return None
        dest = refill_raw_dir / rel_csv
        if not (dest.exists() and dest.stat().st_size > 44):
            dest.parent.mkdir(parents=True, exist_ok=True)
            wav_bytes = fetch_zip_member(ARCHIVES["BD"]["parts"], entry)
            info = sf.info(io.BytesIO(wav_bytes))
            if info.frames <= 0:
                return None
            tmp = dest.with_suffix(".wav.part")
            tmp.write_bytes(wav_bytes)
            tmp.replace(dest)
        row["raw_path"] = str(dest)
        return row

    fetched = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fetch_one, r) for r in candidate_rows]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Fetch Step 2 replacements"):
            try:
                res = fut.result()
                if res is not None:
                    fetched[res["file"]] = res
            except Exception as exc:
                logger.warning(f"Fetch warning: {exc}")

    # Apply Step 1 QC + Normalization + Exact Duplicate Hash Check in deterministic candidate order
    accepted_rows = []
    added_by_stream: dict[str, int] = defaultdict(int)
    qc_rejected = 0
    dup_hash_rejected = 0

    overlap_spks = set(pd.read_csv(manifests_dir / "speechfake_speaker_overlap.csv")["speaker_id"].astype(str))

    for row in candidate_rows:
        src_csv = row["source_csv"]
        if added_by_stream[src_csv] >= deficits[src_csv]:
            continue
        cand = fetched.get(row["file"])
        if cand is None:
            continue

        raw_path = Path(cand["raw_path"])
        passed, reasons, metrics, norm_mono, sr = evaluate_and_normalize(raw_path)
        if not passed or norm_mono is None:
            qc_rejected += 1
            continue

        out_wav = refill_proc_dir / cand["file"]
        write_new_wav(out_wav, norm_mono, sr)
        wh, ph, dur, _, _ = compute_hashes_and_features(out_wav)

        if (wh in existing_wav_hashes) or (ph in existing_pcm_hashes):
            dup_hash_rejected += 1
            continue

        existing_wav_hashes.add(wh)
        existing_pcm_hashes.add(ph)

        orig_label = str(cand["label"]).strip().lower()
        norm_label = LABEL_MAP.get(orig_label, orig_label)
        spk_id, spk_type = classify_speaker_id(cand["speaker"], "BD")
        model_name = str(cand["model"]).strip()
        gen_type = str(cand["generator"]).strip()
        utt_stem = extract_utterance_stem(cand["file"])

        accepted_rows.append({
            "path": str(out_wav),
            "raw_path": str(raw_path),
            "csv_rel_path": cand["file"],
            "dataset": "speechfake",
            "source_dataset": "inclusionAI/SPEECHFAKE",
            "corpus": "BD",
            "source_csv": src_csv,
            "original_label": orig_label,
            "label": norm_label,
            "generator": model_name,
            "generator_type": gen_type,
            "speaker_id": spk_id,
            "speaker_id_type": spk_type,
            "utterance_stem": utt_stem,
            "original_duration": metrics["original_duration"],
            "post_trim_duration_50dB": metrics["post_trim_duration_50dB"],
            "original_sample_rate": metrics["original_sample_rate"],
            "raw_active_rms_db": metrics["raw_active_rms_db"],
            "processed_active_rms_db": metrics["processed_active_rms_db"],
            "processed_peak_amp": metrics["processed_peak_amp"],
            "peak_limited": metrics["peak_limited"],
            "is_refill": True,
            "processing_history": "step2_dup_refill_qc_pass|active_rms_-23dBFS_peak_-1dBFS|step2_hash_verified",
            "split": "",
            "speaker_overlap_real_fake": spk_id in overlap_spks,
            "wav_sha256": wh,
            "pcm_sha256": ph,
            "measured_duration": round(dur, 4),
            "canonical_utterance_id": canonical_utterance_id(utt_stem),
            "exact_dup_group_id": "",
            "exact_dup_conflict_flag": False,
            "near_duplicate_group_id": "singleton",
            "near_duplicate_group_size": 1,
        })
        added_by_stream[src_csv] += 1

    logger.info(
        f"Replacement selection: accepted={len(accepted_rows)}/{sum(deficits.values())}, "
        f"qc_rejected={qc_rejected}, dup_hash_rejected={dup_hash_rejected}"
    )
    if len(accepted_rows) != sum(deficits.values()):
        raise RuntimeError(f"Shortfall: accepted {len(accepted_rows)} vs needed {sum(deficits.values())}")

    # Combine preserved Step 2 rows + 64 validated replacements into v2 manifest
    v2_df = pd.concat([step2_df, pd.DataFrame(accepted_rows)], ignore_index=True)

    # Recompute near-duplicate groups cleanly across all 40,000 v2 rows (preserving existing links + checking new 64)
    prev_pairs = pd.read_csv(manifests_dir / "speechfake_step2_near_duplicates.csv", keep_default_na=False)
    id_to_idx = {cid: i for i, cid in enumerate(v2_df["csv_rel_path"])}
    uf = UnionFind(len(v2_df))
    for r in prev_pairs.itertuples():
        ia, ib = id_to_idx.get(r.id_a), id_to_idx.get(r.id_b)
        if ia is not None and ib is not None:
            uf.union(ia, ib)

    # Link any shared canonical_utterance_id involving the 64 new clips & record pair evidence
    utt_map: dict[str, list[int]] = defaultdict(list)
    for idx, u in enumerate(v2_df["canonical_utterance_id"]):
        utt_map[u].append(idx)

    new_start_idx = len(step2_df)
    extra_pair_rows = []
    for idx in range(new_start_idx, len(v2_df)):
        u = v2_df.at[idx, "canonical_utterance_id"]
        peers = [p for p in utt_map[u] if p != idx]
        if not peers:
            continue
        _, _, d_new, v1_new, v2_new = compute_hashes_and_features(Path(v2_df.at[idx, "path"]))
        for p in peers:
            uf.union(idx, p)
            _, _, d_p, v1_p, v2_p = compute_hashes_and_features(Path(v2_df.at[p, "path"]))
            rel_dur = abs(d_new - d_p) / max(d_new, d_p, 1e-6)
            cos_env = float(np.dot(v1_new, v1_p)) if (v1_new is not None and v1_p is not None) else 0.0
            cos_log = float(np.dot(v2_new, v2_p)) if (v2_new is not None and v2_p is not None) else 0.0
            val = (cos_env > 0.995) and (cos_log > 0.970) and (rel_dur < 0.05)
            extra_pair_rows.append({
                "id_a": v2_df.at[p, "csv_rel_path"],
                "id_b": v2_df.at[idx, "csv_rel_path"],
                "label_a": v2_df.at[p, "label"],
                "label_b": v2_df.at[idx, "label"],
                "corpus_a": v2_df.at[p, "corpus"],
                "corpus_b": v2_df.at[idx, "corpus"],
                "generator_a": v2_df.at[p, "generator"],
                "generator_b": v2_df.at[idx, "generator"],
                "generator_type_a": v2_df.at[p, "generator_type"],
                "generator_type_b": v2_df.at[idx, "generator_type"],
                "canonical_utt_a": u,
                "canonical_utt_b": u,
                "duration_a": d_p,
                "duration_b": d_new,
                "rel_dur_diff": round(rel_dur, 4),
                "cos_env_spec": round(cos_env, 5),
                "cos_log_mel": round(cos_log, 5),
                "validated_acoustic_match": val,
                "link_type": "shared_utterance+validated_acoustic" if val else "shared_source_utterance",
            })

    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(v2_df)):
        comp_members[uf.find(idx)].append(idx)
    multi_comps = sorted([sorted(m) for m in comp_members.values() if len(m) > 1], key=lambda m: m[0])

    nd_ids = ["singleton"] * len(v2_df)
    nd_sizes = [1] * len(v2_df)
    for g_idx, members in enumerate(multi_comps, 1):
        gid = f"NDG_{g_idx:05d}"
        for m in members:
            nd_ids[m] = gid
            nd_sizes[m] = len(members)
    v2_df["near_duplicate_group_id"] = nd_ids
    v2_df["near_duplicate_group_size"] = nd_sizes

    v2_manifest_path = manifests_dir / "speechfake_step2_v2_manifest.csv"
    v2_df.to_csv(v2_manifest_path, index=False)

    v2_near_pairs_path = manifests_dir / "speechfake_step2_v2_near_duplicates.csv"
    v2_pairs = pd.concat([prev_pairs, pd.DataFrame(extra_pair_rows)], ignore_index=True)
    v2_pairs.to_csv(v2_near_pairs_path, index=False)

    # Recheck exact duplicate counts on v2
    pcm_vc = v2_df["pcm_sha256"].value_counts()
    wav_vc = v2_df["wav_sha256"].value_counts()
    rem_pcm_dups = pcm_vc[pcm_vc > 1]
    all_rem_flagged = bool(v2_df[v2_df["pcm_sha256"].isin(rem_pcm_dups.index)]["exact_dup_conflict_flag"].all())

    # Compare stream quotas against original speechfake_selected_ids.csv
    orig_sel["stream"] = orig_sel.apply(lambda r: r["corpus"] if r["normalized_label"] == "real" else f"{r['generator']}|{r['model']}", axis=1)
    v2_df["stream"] = v2_df.apply(lambda r: r["corpus"] if r["label"] == "real" else f"{r['generator_type']}|{r['generator']}", axis=1)
    quota_diffs = {
        st: (int((orig_sel["stream"] == st).sum()), int((v2_df["stream"] == st).sum()))
        for st in sorted(orig_sel["stream"].unique())
        if int((orig_sel["stream"] == st).sum()) != int((v2_df["stream"] == st).sum())
    }

    report = {
        "step": "Step 2 Corrective Refill -> v2 Manifest",
        "deficits_by_source_csv": deficits,
        "added_by_source_csv": dict(added_by_stream),
        "candidates_rejected_by_step1_qc": int(qc_rejected),
        "candidates_rejected_by_duplicate_hash": int(dup_hash_rejected),
        "v2_total_rows": int(len(v2_df)),
        "v2_by_label": v2_df["label"].value_counts().to_dict(),
        "v2_unique_csv_rel_path": int(v2_df["csv_rel_path"].nunique()),
        "v2_unique_wav_sha256": int(v2_df["wav_sha256"].nunique()),
        "v2_unique_pcm_sha256": int(v2_df["pcm_sha256"].nunique()),
        "v2_remaining_dup_groups": int(len(rem_pcm_dups)),
        "v2_all_remaining_dups_are_flagged_conflicts": all_rem_flagged,
        "stream_quota_mismatches_vs_original": quota_diffs,
        "v2_multi_member_near_dup_groups": int(len(multi_comps)),
        "v2_new_shared_utterance_links_from_refill": int(len(extra_pair_rows)),
        "outputs": {
            "v2_manifest_csv": str(v2_manifest_path),
            "v2_near_duplicates_csv": str(v2_near_pairs_path),
            "refill_raw_dir": str(refill_raw_dir),
            "refill_proc_dir": str(refill_proc_dir),
        },
    }
    rep_path = manifests_dir / "speechfake_step2_v2_refill_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        f"Step 2 v2 complete: rows={len(v2_df):,}, labels={report['v2_by_label']}, "
        f"rem_dup_groups={len(rem_pcm_dups)} (all_flagged={all_rem_flagged}), quota_diffs={quota_diffs}"
    )
    logger.info(f"Report -> {rep_path} | Log -> {log_path}")


if __name__ == "__main__":
    main()
