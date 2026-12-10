# English Voice-Clone Detector (Data Prep Pipeline)

## Directory Layout
- `configs/config.yaml`: Single central config for paths, audio parameters, seed, and clip targets.
- `scripts/`: Independent scripts per dataset and stage (download, manifest, clean, split).
- `manifests/`: Per-dataset manifest CSVs (ignored by git).
- `logs/`: Execution logs for every script run (ignored by git).
- `tests/`: Automated sanity and leakage checks.
- External data & environment (outside OneDrive): `C:\VoiceCloningData\raw`, `C:\VoiceCloningData\processed`, `C:\VoiceCloningData\.venv`.

## Quick Start (PowerShell)
1. Activate the virtual environment:
   ```powershell
   C:\VoiceCloningData\.venv\Scripts\Activate.ps1
   ```
2. Run tests:
   ```powershell
   pytest tests/
   ```
