# Project-Wide Research and Dataset Requirements

You are assisting me in developing an AI-generated voice detection research project.

Your responsibility is to ensure that the dataset preparation, preprocessing, model training and evaluation follow proper machine learning research practices.

## 1. Unseen AI Generator Generalization
- Maintain generator names in the dataset manifests.
- Do not randomly distribute clips from every generator across all splits.
- Reserve one or more complete AI generators for testing only.
- The model must not see these generators during training or validation.
- Evaluate whether the model can detect AI-generated speech from unfamiliar generators.
- Report performance separately for seen and unseen generators.

## 2. Genuine Speech and Recording Conditions
- Include genuine speech recorded under different conditions wherever data is available.
- Prioritize laptop, webcam and microphone recordings.
- Include clean studio, mobile and noisy recordings when available.
- Use realistic audio augmentation such as background noise, reverberation and compression.
- Preserve the REAL label when augmenting genuine recordings.
- Apply appropriate augmentation to fake recordings too, where justified.
- Do not assume poor audio quality means synthetic speech.
- Measure false positives separately for different recording conditions.

## 3. Audio Standardization
Standardize the audio before model training:
- Sample rate: 16,000 Hz.
- Channels: Mono.
- Segment duration: 4 seconds.
- Use consistent audio encoding.
- Use proper resampling rather than simply deleting samples.
- Handle clips shorter than 4 seconds using an explicitly documented policy.
- Never silently repeat short clips to fill the required duration.

## 4. Prevent Dataset Shortcut Learning
- Maintain dataset-source information in every manifest.
- Do not allow the model to identify REAL/FAKE labels simply from dataset identity, file format, sample rate or recording conditions.
- Inspect differences between real and fake audio sources.
- Use mixed-source training data wherever possible.
- Include cross-dataset evaluation, where a separate dataset is kept out of training.
- Report any remaining dataset bias or limitations.

## 5. Prevent Speaker Leakage
- Keep recordings from the same known speaker in the same data split.
- Never allow a known speaker to appear in both training and testing.
- Preserve speaker IDs wherever available.
- If speaker IDs are missing, mark them as unavailable.
- Do not invent speaker IDs.
- Clearly report that speaker separation cannot be guaranteed for sources without reliable IDs.

## 6. Reproducibility
- Use fixed random seeds.
- Keep all important settings in configuration files.
- Record dataset versions, source names and preprocessing settings.
- Save logs and evaluation results.
- Make scripts resumable wherever possible.
- Keep training, validation and testing datasets separate.
- Never silently remove records or change labels.

## 7. Research Evaluation
Eventually evaluate the model using:
1. Random-split baseline.
2. Unseen-generator testing.
3. Cross-dataset testing.
4. Noisy genuine-speech testing.
5. Modern voice-clone testing.

Report:
- Accuracy.
- Precision.
- Recall.
- F1-score.
- False Positive Rate (FPR).
- False Negative Rate (FNR).
- Equal Error Rate (EER), where appropriate.
- Confusion matrix.
- Per-generator and per-recording-condition performance.

Do not claim that the model solves voice deepfake detection completely. Report limitations honestly.

## 8. IMPORTANT: Workflow Restrictions
- We are currently following a staged dataset preparation workflow.
- Do not skip stages.
- Do not start a later stage without my explicit approval.
- Do not download large datasets without approval.
- Do not install heavy packages without approval.
- Do not train any model before dataset preparation and splitting are completed.
- Do not delete or overwrite existing project files.
- Inspect existing scripts and configurations before modifying anything.

## Current instruction
For now, treat these as project-wide research requirements. Do not start implementing future training or evaluation experiments.

We are currently at the end of Stage 2. Stage 3 (manifest creation) requires my explicit approval.

First, acknowledge these requirements and explain how you will preserve them throughout the project. Do not execute any new operations until I approve them.