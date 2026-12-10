"""Stage 3 verification tests for generated manifests and speaker-overlap invariants."""

from pathlib import Path
import json
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_speechfake_manifest_and_overlap_invariants() -> None:
    manifest_path = PROJECT_ROOT / "manifests" / "speechfake_manifest.csv"
    overlap_path = PROJECT_ROOT / "manifests" / "speechfake_speaker_overlap.csv"
    audit_path = PROJECT_ROOT / "manifests" / "speechfake_audit_report.json"
    pool_path = PROJECT_ROOT / "manifests" / "speechfake_candidate_pool_audit.json"
    for p in (manifest_path, overlap_path, audit_path, pool_path):
        assert p.exists()

    df = pd.read_csv(manifest_path, keep_default_na=False)
    assert len(df) == 992
    assert set(df["label"].unique()) == {"real", "fake"}
    assert set(df["language"].unique()) == {"en"}
    assert (df["split"] == "").all()

    cv = df[df["corpus"] == "CommonVoice"]
    assert len(cv) == 300
    assert (cv["speaker_id"] == "unavailable").all()
    assert (cv["speaker_id_type"] == "unavailable").all()

    overlap = pd.read_csv(overlap_path)
    assert len(overlap) == 218
    assert (overlap["appears_in_both_real_and_fake"]).all()

    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    assert pool["fake_md_edgetts_count"] == 20000
    assert any("TTS_MeloTTS_en.csv" in e["csv"] for e in pool["excluded_csvs"])
