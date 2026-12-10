"""Stage 2: Download a small, balanced sample (~1,000 clips) from wqz995/AUDETER via HTTP Range streaming."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import httpx2 as httpx
import soundfile as sf
from huggingface_hub import HfApi
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

DATASET_REPO = "wqz995/AUDETER"
RANGE_BYTES_PER_SHARD = 32 * 1024 * 1024  # 32 MB cap per shard stream


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a small AUDETER test sample.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--total-clips", type=int, default=None, help="Override total sample clips")
    return parser.parse_args()


def discover_shards() -> list[dict]:
    """List all .tar shards in wqz995/AUDETER grouped by (corpus, category, generator, split)."""
    api = HfApi()
    info = api.dataset_info(DATASET_REPO, files_metadata=True)
    shards = []
    for sib in info.siblings:
        if not sib.rfilename.endswith(".tar"):
            continue
        parts = sib.rfilename.split("/")
        if len(parts) < 5:
            continue
        shards.append({
            "rfilename": sib.rfilename,
            "corpus": parts[0],
            "category": parts[1],
            "generator": parts[2],
            "split": parts[3],
            "size": sib.size or 0,
        })
    return shards


def stream_wavs_from_tar_url(url: str, max_clips: int, out_dir: Path, logger) -> list[dict]:
    """Stream only the first RANGE_BYTES_PER_SHARD bytes of a remote .tar and extract up to max_clips WAVs."""
    headers = {"Range": f"bytes=0-{RANGE_BYTES_PER_SHARD - 1}"}
    extracted = []
    out_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code not in (200, 206):
                logger.warning(f"HTTP {resp.status_code} for {url}")
                return extracted
            raw_stream = resp.iter_bytes(chunk_size=65536)
            buf = bytearray()
            stream_exhausted = False

            def read_exact(n: int) -> bytes:
                nonlocal stream_exhausted
                while len(buf) < n and not stream_exhausted:
                    try:
                        chunk = next(raw_stream)
                        if chunk:
                            buf.extend(chunk)
                    except StopIteration:
                        stream_exhausted = True
                        break
                out = bytes(buf[:n])
                del buf[:n]
                return out

            while len(extracted) < max_clips:
                hdr_bytes = read_exact(512)
                if len(hdr_bytes) < 512 or hdr_bytes == b"\x00" * 512:
                    break
                try:
                    tar_info = tarfile.TarInfo.frombuf(hdr_bytes, encoding="utf-8", errors="replace")
                except tarfile.HeaderError:
                    break

                # Handle PAX / GNU longname headers if any, or skip non-regular files
                payload_size = tar_info.size
                padded_size = ((payload_size + 511) // 512) * 512
                payload = read_exact(padded_size)[:payload_size]
                if len(payload) < payload_size:
                    break

                if tar_info.isreg() and tar_info.name.lower().endswith(".wav"):
                    safe_name = Path(tar_info.name).name
                    dest_path = out_dir / safe_name
                    dest_path.write_bytes(payload)
                    try:
                        audio_info = sf.info(io.BytesIO(payload))
                        extracted.append({
                            "file_path": str(dest_path),
                            "tar_member": tar_info.name,
                            "sample_rate": audio_info.samplerate,
                            "channels": audio_info.channels,
                            "frames": audio_info.frames,
                            "duration_sec": round(audio_info.duration, 4),
                            "subtype": audio_info.subtype,
                            "format": audio_info.format,
                        })
                    except Exception as exc:
                        logger.warning(f"Corrupt WAV {tar_info.name}: {exc}")
    return extracted


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    logger, log_path = setup_logger("audeter_sample", cfg["paths"]["logs_dir"])

    target_total = args.total_clips or cfg["targets"]["sample_clips_per_dataset"]
    sample_root = resolve_path(cfg["paths"]["raw_data_dir"]) / "audeter_sample"
    sample_root.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting AUDETER sample download: target={target_total} clips -> {sample_root}")
    shards = discover_shards()
    logger.info(f"Discovered {len(shards)} .tar shards on {DATASET_REPO}")

    # Pick one shard per (corpus, category, generator) cleanly (preferring v0.tar / non-space splits)
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for sh in shards:
        grouped[(sh["corpus"], sh["category"], sh["generator"])].append(sh)

    selected_shards = []
    for key in sorted(grouped.keys()):
        candidates = sorted(grouped[key], key=lambda s: (s["split"].endswith(" "), s["rfilename"]))
        selected_shards.append(candidates[0])

    clips_per_shard = max(1, (target_total + len(selected_shards) - 1) // len(selected_shards))
    logger.info(f"Sampling ~{clips_per_shard} clips from each of {len(selected_shards)} (corpus, category, generator) groups")

    records = []
    for sh in tqdm(selected_shards, desc="AUDETER sample"):
        if len(records) >= target_total:
            break
        remaining = target_total - len(records)
        take = min(clips_per_shard, remaining)
        url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/{sh['rfilename']}"
        out_dir = sample_root / sh["corpus"] / sh["category"] / sh["generator"] / sh["split"].strip()
        items = stream_wavs_from_tar_url(url, take, out_dir, logger)
        for item in items:
            item.update({
                "corpus": sh["corpus"],
                "category": sh["category"],
                "generator": sh["generator"],
                "split_folder": sh["split"],
                "source_tar": sh["rfilename"],
                "label": "fake",
            })
            records.append(item)

    summary_path = sample_root / "sample_inspection.json"
    summary_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    logger.info(f"Extracted {len(records)} AUDETER sample clips. Inspection JSON: {summary_path}")
    logger.info(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
