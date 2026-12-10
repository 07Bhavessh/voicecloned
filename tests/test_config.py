"""Basic configuration and directory sanity checks for Stage 1."""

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
    assert cfg["audio"]["segment_seconds"] == 4.0
    assert cfg["audio"]["min_clip_seconds"] == 1.0
    assert cfg["targets"]["sample_clips_per_dataset"] == 1000
    assert cfg["targets"]["datasets"]["audeter"]["target_clips"] == 50000
    assert cfg["targets"]["datasets"]["speechfake"]["target_clips"] == 100000
