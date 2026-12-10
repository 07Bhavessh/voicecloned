"""Configuration and allocation guardrail checks for Stage 2."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config


def test_config_values() -> None:
    cfg = load_config()
    assert cfg["project"]["language"] == "en"
    assert cfg["project"]["seed"] == 42
    assert cfg["audio"]["sample_rate"] == 16000
    assert cfg["audio"]["channels"] == 1
    assert cfg["audio"]["sample_width_bits"] == 16
    assert cfg["audio"]["min_clip_seconds"] == 1.0

    targets = cfg["targets"]
    assert targets["total_clips"] == 200000
    assert targets["phase_a_clips"] == 160000
    assert targets["phase_b_clips"] == 40000

    ds = targets["datasets"]
    assert ds["asvspoof5"]["target_clips"] == 80000
    assert ds["speechfake"]["target_clips"] == 40000
    assert ds["for"]["target_clips"] == 40000
    assert ds["deepspeak_v2"]["target_clips"] == 40000
    assert ds["deepspeak_v2"]["enabled"] is False

    total_allocated = sum(v["target_clips"] for v in ds.values())
    assert total_allocated == targets["total_clips"]
    for name, meta in ds.items():
        assert meta["target_clips"] / total_allocated <= targets["guardrails"]["max_dataset_share"], name
