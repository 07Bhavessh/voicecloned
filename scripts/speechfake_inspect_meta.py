"""Stage 2 (Part B1): Download SpeechFake metadata.zip (44.77 MB) and inspect English counts & schema."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import httpx2 as httpx
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path, set_seed, setup_logger

METADATA_URL = "https://modelscope.cn/datasets/inclusionAI/SPEECHFAKE/resolve/master/metadata/metadata.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and inspect SpeechFake metadata.zip")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    return parser.parse_args()


def download_file_resumable(url: str, dest: Path, logger) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and zipfile.is_zipfile(dest):
        logger.info(f"Using existing valid zip: {dest}")
        return
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    existing = tmp_path.stat().st_size if tmp_path.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 200 and existing > 0:
                existing = 0
                tmp_path.unlink(missing_ok=True)
            elif resp.status_code not in (200, 206):
                raise RuntimeError(f"Failed downloading {url}: HTTP {resp.status_code}")

            total = resp.headers.get("content-length")
            total_size = (int(total) + existing) if total else None
            mode = "ab" if existing > 0 and resp.status_code == 206 else "wb"
            with tmp_path.open(mode) as handle, tqdm(
                total=total_size,
                initial=existing,
                unit="B",
                unit_scale=True,
                desc=dest.name,
            ) as pbar:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    handle.write(chunk)
                    pbar.update(len(chunk))
    tmp_path.replace(dest)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    logger, log_path = setup_logger("speechfake_inspect_meta", cfg["paths"]["logs_dir"])

    meta_root = resolve_path(cfg["paths"]["raw_data_dir"]) / "speechfake_metadata"
    zip_path = meta_root / "metadata.zip"
    extract_dir = meta_root / "extracted"

    logger.info(f"Downloading SpeechFake metadata.zip -> {zip_path}")
    download_file_resumable(METADATA_URL, zip_path, logger)

    if not extract_dir.exists() or not any(extract_dir.rglob("*.csv")):
        logger.info(f"Extracting {zip_path} -> {extract_dir}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    csv_files = sorted(extract_dir.rglob("*.csv"))
    logger.info(f"Found {len(csv_files)} CSV files in metadata.zip")
    for p in csv_files[:30]:
        logger.info(f"  CSV: {p.relative_to(extract_dir)}")
    if len(csv_files) > 30:
        logger.info(f"  ... ({len(csv_files) - 30} more CSVs)")

    # Summarize BD and Real CSVs
    for group in ["BD", "Real"]:
        group_csvs = [p for p in csv_files if group in p.relative_to(extract_dir).parts[:2]]
        logger.info(f"=== Group {group}: {len(group_csvs)} CSVs ===")
        for p in group_csvs:
            try:
                df = pd.read_csv(p, nrows=5)
                if group == "BD" and p == group_csvs[0]:
                    logger.info(f"  Sample columns ({p.name}): {list(df.columns)}")
                    logger.info(f"  Sample rows:\n{df.head(3).to_string(index=False)}")
                full = pd.read_csv(p)
                lang_col = "language" if "language" in full.columns else None
                en_count = int((full[lang_col] == "en").sum()) if lang_col else len(full)
                labels = full["label"].value_counts().to_dict() if "label" in full.columns else {}
                logger.info(f"  {p.relative_to(extract_dir)}: total={len(full)}, en={en_count}, labels={labels}")
            except Exception as exc:
                logger.warning(f"  Failed reading {p}: {exc}")

    logger.info(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
