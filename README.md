# English Voice-Clone Detector — Data Preparation & Research Audit Pipeline

This repository contains the reproducible dataset preparation, cleaning, deduplication, provenance auditing, leakage-resistant splitting, shortcut diagnostics, and automated verification suite for the **English-only AI-generated voice detection research project** (`AGENTS.md`).

> **Milestone Status**: **SpeechFake Phase A Preparation is COMPLETE and FROZEN** (**Overall Stages 1–4 / SpeechFake Steps 1–5**).  
> **Paused Before**: ASVspoof 5, Fake-or-Real (FoR), DeepSpeak v2 (Phase B), cross-dataset integration, and model training.

---

## Datasets Used & Exact Provenance

Because audio (`.wav`) and generated manifest `.csv` files are intentionally excluded from Git, any agent or collaborator can reproduce the exact dataset from the upstream sources below (`seed: 42`):

### 1. Currently Processed & Frozen (Phase A — Dataset #1)
- **SpeechFake (English subset)** — `40,000` selected clips (`20,000` REAL / `20,000` FAKE) → `53,450` `2.0 s` windows (`24,426` frozen train / `11,536` val balanced / `16,474` val unbalanced)
  - **Upstream Source**: ModelScope `inclusionAI/SPEECHFAKE` (`https://modelscope.cn/datasets/inclusionAI/SPEECHFAKE`, files resolved under `https://modelscope.cn/datasets/inclusionAI/SPEECHFAKE/resolve/master`)
  - **Licence**: `CC BY 4.0`
  - **REAL Corpora (`20,000` source clips, `language == 'en'`)**:
    - `CommonVoice` (`14,000` from `Real/CommonVoice.csv` / `Real/CommonVoice.zip` — speaker IDs unavailable)
    - `LibriTTS` (`3,000` from `Real/LibriTTS.csv` / `Real/LibriTTS.zip` — `LTxxxx` human speakers)
    - `VCTK` (`3,000` from `Real/VCTK.csv` / `Real/VCTK-Corpus.zip` — `VCxxxx` human speakers)
  - **FAKE Generators (`20,000` source clips across `30` open-source `BD/*.csv` streams, `language == 'en'`)**:
    - **Neural Vocoders (`NV`, `8` streams)**: `BigVGAN`, `FastDiff`, `FullBandMelGAN`, `HifiGAN`, `MelGAN`, `ParallelWaveGAN`, `StyleMelGAN`, `WaveGlow`
    - **Text-to-Speech (`TTS`, `15` streams)**: `ChatTTS`, `CosyVoice`, `DiffGANTTS`, `FastSpeech2`, `FireRedTTS` *(held out 100% in `val`)*, `FishSpeech`, `GlowTTS`, `MeloTTS` *(from `BD/TTS_MeloTTS.csv` filtered by `language == 'en'`; `MD/TTS_MeloTTS_en.csv` excluded for mislabeled Chinese rows)*, `ParlerTTS`, `PortaSpeech`, `ProDiffTTS`, `StyleTTS2`, `Tacotron2`, `Tortoise`, `WaveNet`
    - **Voice Conversion (`VC`, `7` streams)**: `CosyVoice` (`CosyVoice_VC`), `FishSpeech` (`Fish_VC`), `GPTSoVITS` (`GPTSoVITS_VC`), `OpenVoice`, `OpenVoiceTTS` (`OpenVoice_VC`), `SeedVC` *(CommonVoice sources converted into single LibriTTS target `LT0103`; kept 100% in `train`)*, `StarGAN`
  - **Note on commercial APIs**: SpeechFake's 10 commercial API generators are NOT released in the public dataset; all 30 downloaded streams are open-source models.

### 2. Planned / Configured Datasets (`configs/config.yaml` — Not Yet Downloaded or Processed)
- **ASVspoof 5** (`80,000` target clips, Phase A): Zenodo selective archives (`ODC-By` licence, to confirm in Stage 6) — *not started*.
- **Fake-or-Real (FoR)** (`40,000` target clips, Phase A): Kaggle (`mohammedabdeldayem/the-fake-or-real-dataset`) & York University (`bil.eecs.yorku.ca/datasets`, `GPLv3` licence to confirm in Stage 5) — *not started*.
- **DeepSpeak v2** (`40,000` target clips, Phase B, `enabled: false`): Hugging Face gated dataset `faridlab/deepspeak_v2` — *not started until Phase B approval*.
- **External Evaluation-Only Sets (Never in Training)**: `Deepfake-Eval-2024`, user-generated `HeyGen`/`KikVoice`/`Uberduck` clips, and separate consented genuine microphone benchmark (`genuine_mic_benchmark: enabled: false`).

---

## Repository & Data Policy (For Auditing AI Agents)

- **No audio files or large CSV manifests are committed to Git** (`.gitignore` excludes `data/`, `*.wav`, `manifests/*.csv`, `logs/*.log`, `.venv/`).
- **Audio & environment storage (Windows local)**:
  - Python virtual environment: `C:\VoiceCloningData\.venv` (`Python 3.14.6`)
  - Raw & processed audio: `C:\VoiceCloningData\raw\` and `C:\VoiceCloningData\processed\`
  - Local generated manifests & logs: `manifests/*.csv` and `logs/*.log`
- **Tracked verifiable artifacts**: All pipeline scripts (`scripts/`), central config & frozen reproducibility metadata (`configs/`), automated test suite (`tests/`), and complete JSON audit reports (`manifests/*.json`).

---

## Stage-by-Stage Index (Two Numbering Systems Kept Distinct)

| Overall Stage | SpeechFake Step | Purpose | Entry Script(s) | Key JSON Report(s) |
| :--- | :--- | :--- | :--- | :--- |
| *Setup / Pre-audit* | — | Config, 40k selection, raw manifest & pre-clean baseline | `scripts/speechfake_select_download.py`, `scripts/speechfake_manifest.py`, `scripts/speechfake_shortcut_check.py` | `manifests/speechfake_audit_report.json`, `manifests/speechfake_candidate_pool_audit.json`, `manifests/speechfake_shortcut_report.json` |
| **Overall Stage 1** | **Step 1** | Raw-preserving QC (`post_trim < 1.0 s`, `RMS < -50 dBFS`, clipping `> 0.5%`), `-23 dBFS` active-RMS normalization (`-1 dBFS` ceiling), `16 kHz mono PCM_16`, `1,116` same-stream refills | `scripts/speechfake_step1_qc.py` | `manifests/speechfake_step1_report.json` |
| **Overall Stage 1** | **Step 2** (+ v2 refill) | Dual WAV+PCM SHA-256 dedup (`64` clean FAKE duplicates excluded & refilled; `8` NV conflict groups / `16` rows preserved & flagged), acoustic + utterance near-dup grouping | `scripts/speechfake_step2_dedup.py`, `scripts/speechfake_step2_refill.py` | `manifests/speechfake_step2_exact_duplicates_report.json`, `manifests/speechfake_step2_near_duplicates_report.json`, `manifests/speechfake_step2_v2_refill_report.json` |
| *Provenance & Reconciliation Audit* | *Stage 3 Overlap Audit* | Separates target vs source vs synthetic preset speaker IDs; SeedVC source audit (`170` linked CommonVoice utterances); normalizes `_gen`/`_pXXX` canonical IDs; reconciles `341` overlaps, `475` pairs, `5` separate graphs | `scripts/speechfake_stage3_overlap_audit.py`, `scripts/speechfake_stage3_reconciliation.py` | `manifests/speechfake_stage3_overlap_report.json`, `manifests/speechfake_stage3_reconciliation_report.json`, `manifests/speechfake_duration_analysis_report.json` |
| **Overall Stage 2** | **Step 3A** | Bounded atomic grouping (`21,934` groups, `max = 168`) using `true_canonical_utterance_id`, `EDG`, `NDG`, `real_nv_speaker_id`, `vc_source_speaker_id`; `TTS\|FireRedTTS` held out 100% in `val`; `VC\|SeedVC` atomic in `train`; Policy B non-bridging `vc_target` & `tts_text_origin` | `scripts/speechfake_step3a_grouping_split.py` | `manifests/speechfake_step3a_split_report.json` |
| **Overall Stage 2** | **Step 3B** | Split-aware non-overlapping `2.0 s` windowing (`max 2`/clip, `-50 dBFS` symmetric trim + `50 ms` pad, no zero-padding, `-23 dBFS` RMS / `-1 dBFS` peak); independent duration-bin balancing inside `train` & `val` (`val` unbalanced preserved) | `scripts/speechfake_step3b_windowing.py` | `manifests/speechfake_step3b_windowing_report.json` |
| **Overall Stage 3** | **Step 4** | Shortcut re-measurement across `53,450` windows (`25` Tier-1 acoustic features + `6` secondary Tier-2 pipeline fields); `split_group_id`-aware 5-fold `GroupKFold` (`LogReg`, `RF`, `GBM`); balanced & unbalanced `val`; mitigation ablations (`0` audio edits) | `scripts/speechfake_step4_shortcut_audit.py` | `manifests/speechfake_step4_shortcut_report.json` |
| **Overall Stage 4** | **Step 5** | Final grouping verification, `14`-point leakage audit (`PASS`), missing provenance report, SHA-256 reproducibility lock, and split freeze | `scripts/speechfake_step5_final_freeze.py` | `manifests/speechfake_step5_final_report.json`, `manifests/speechfake_step5_leakage_audit.json`, `manifests/speechfake_step5_missing_provenance.json`, `configs/speechfake_reproducibility.json` |

---

## Frozen SpeechFake Phase A Summary (Verified Invariants)

- **Source & Window Counts**:
  - `40,000` Step 3A source clips (`21,934` bounded atomic groups) → `53,450` valid `2.0 s` windows (`33,664` source clips survived `>= 2.0 s`; `6,336` clips excluded `< 2.0 s` + `13` near-silent second windows = `6,349` exclusions).
  - **Frozen Train Balanced (`speechfake_step5_train_manifest.csv`)**: `24,426` windows (`12,213` REAL / `12,213` FAKE; `FireRedTTS = 0`, `SeedVC = 1,099`).
  - **Frozen Val Balanced (`speechfake_step5_val_balanced_manifest.csv`)**: `11,536` windows (`5,768` REAL / `5,768` FAKE; `FireRedTTS = 841`, `SeedVC = 0`).
  - **Frozen Val Unbalanced (`speechfake_step5_val_unbalanced_manifest.csv`)**: `16,474` windows (`9,574` REAL / `6,900` FAKE; `FireRedTTS = 953`, `SeedVC = 0`).
- **Leakage Audit (`manifests/speechfake_step5_leakage_audit.json`)**: `14 / 14` checks **`PASS`** (`0` cross-split overlap on `source_clip_id`, `split_group_id`, `true_canonical_utterance_id`, `EDG`, `NDG`, `real_nv_speaker_id`, `vc_source_speaker_id`; `100%` of `FireRedTTS` in `val`; `100%` of `SeedVC` + `170` linked CommonVoice utterances in `train`).
- **Shortcut Audit (`manifests/speechfake_step4_shortcut_report.json`)**:
  - Primary Tier-1 Random Forest balanced `val` ROC-AUC: **`0.79554`** (`FireRedTTS` held-out ROC-AUC = **`0.57114`**, Recall = **`13.22%`**; non-`FireRedTTS` = **`0.84171`**).
  - Key drivers: `CommonVoice` MP3 HF attenuation (`hf_steepness_db`, `e_7_8k`), `dc_offset`, `spectral_flatness`, `exact_zero_frac`, plus generator-specific signatures (`0` destructive audio edits applied).
  - All `6` Tier-2 source-pipeline fields (`original_duration`, `actual_trimmed_duration`, `windows_from_source`, `window_index`, `original_sample_rate`, `is_refill_int`) are restricted to secondary diagnostics only.
- **Documented Limitations (`manifests/speechfake_step5_missing_provenance.json`)**:
  - Speaker IDs are **`unavailable`** for `14,000` CommonVoice REAL clips and `666` SeedVC source utterances (`496` unlinked), so complete speaker separation cannot be claimed within CommonVoice.
  - Exclusion of `< 2.0 s` clips introduces selection bias against short TTS models (`PortaSpeech` `38.83%`, `FastSpeech2` `40.48%` survival).

---

## Verification Instructions for Auditing Agents

```powershell
# 1. Inspect central configuration and reproducibility hashes
Get-Content configs/config.yaml
Get-Content configs/speechfake_reproducibility.json

# 2. Run the full automated verification suite (expects 11 passed)
C:\VoiceCloningData\.venv\Scripts\python.exe -m pytest tests/ -v
```
