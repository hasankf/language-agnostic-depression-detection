# Language-Agnostic Speech-Based Depression Detection

A privacy-preserving, transcript-free acoustic screening pipeline that detects clinical depression purely from **how a person speaks**—ignoring lexical content, grammar, and speaker gender—so a single model trained on English transfers zero-shot across languages.

**Authors:** Hasan Kamal Farooqui, Jassim Mohammed Shameer, Ammar Hasan  
**Repository:** `hasankf/language-agnostic-depression-detection`

---

## 1. Overview & Motivation

Clinical depression alters vocal motor control, resulting in flatter pitch contours, slower speech rates, reduced vocal energy, and longer hesitation pauses. Because these biomarkers arise from physiological and affective states rather than vocabulary, they provide a language-independent signal for automated screening.

Most existing speech-based depression detection models rely on automatic speech recognition (ASR) transcripts or language-specific representations, creating two major barriers:
1. **Language Dependence:** Models tied to English words or syntax cannot generalize to unseen languages without collecting and annotating large target-language datasets.
2. **Patient Privacy:** Transcribing clinical interviews into text exposes sensitive personal narratives.

This project addresses both challenges using **raw $16\text{ kHz}$ mono audio only**, combining dynamic spectral representations, speaker-normalized prosody, word-order-invariant Siamese regularization, adversarial gender disentanglement, and Gated Attention Multiple Instance Learning (MIL).

---

## 2. Datasets & Experimental Setup

Strict speaker-level separation is maintained across all training, validation, and testing splits, with zero target-language leakage during cross-lingual evaluation.

| Dataset & Task | Language | Role in Project | Speakers (Normal / Depressed) | Male / Female |
| :--- | :--- | :--- | :---: | :---: |
| **DAIC-WOZ** (Held-Out Test) | English | In-domain training, validation & testing ($\text{PHQ-8} \ge 10$) | 42 (30 / 12) | 20 / 22 |
| **Androids-Corpus** (Interview) | Italian | Frozen zero-shot cross-lingual test | 116 (52 / 64) | 32 / 84 |
| **Androids-Corpus** (Reading) | Italian | Frozen zero-shot scripted-speech test | 112 (54 / 58) | 32 / 80 |
| **MODMA** (`audio_lanzhou_2015`) | Mandarin | Data access requested; queued zero-shot tonal test | 52 (29 / 23) | Pending access |

* **Data Governance:** Raw clinical audio corpora (`data_daic/`, `Androids-Corpus/`, `audio_lanzhou_2015/`, `*.wav`) and restricted registration forms are excluded via `.gitignore` to ensure compliance with clinical data-use agreements.

---

## 3. Methodology & Model Architecture

![High-Level System Architecture](output/architecture.png)

### Step 1: Audio Cleaning & Participant Isolation
* Virtual interviewer prompts are stripped using time-aligned session transcripts (`{pid}_TRANSCRIPT.csv`).
* Only participant speech turns lasting $\ge 0.5\text{ s}$ are retained, resampled to **$16\text{ kHz}$ mono**, and segmented into fixed **$3.0\text{ s}$ windows** ($48,000$ samples, zero-padded at turn boundaries).

### Step 2: Two-Stream Acoustic Feature Extraction
Every $3.0\text{ s}$ clip is represented by two complementary acoustic streams:
1. **Stream 1 — 3-Channel Dynamic CMN-Mel Spectrogram:** A 64-bin log-Mel spectrogram normalized per window via Cepstral Mean Normalization (CMN) to remove constant microphone and channel bias, stacked with its first-order ($\Delta$, spectral velocity) and second-order ($\Delta\Delta$, spectral acceleration) temporal derivatives.
2. **Stream 2 — 30-Dimensional Speaker-Normalized Prosody:** 30 explicit paralinguistic features normalized relative to speaker baselines, capturing speaker-relative semitone pitch ($F_0$), active-speech loudness dynamics, pause ratios and hesitation timing, syllable-rate amplitude modulation energy, spectral tilt (breathiness vs. tension), MFCC velocity/acceleration ($\Delta, \Delta\Delta$), and zero-crossing rate.

### Step 3: Dual-Stream Encoder & Joint Training Objectives
A 2D CNN encodes the dynamic spectrogram stream while a regularized MLP encodes the 30-d prosody vector, concatenating both into a shared segment representation trained under three joint rules:
* **Class-Weighted Cross-Entropy:** Up-weights the minority Depressed class to prevent majority-class collapse.
* **Siamese Forward-Backward Invariance:** Passes each clip forward and reversed along the time axis, applying a cosine-similarity penalty so the encoder ignores word order and lexical content while preserving pitch range, energy dynamics, and pause proportions.
* **Adversarial Gender Disentanglement:** Attaches a gender classifier via a Gradient Reversal Layer (GRL) to strip male/female vocal pitch shortcuts from the shared embedding.

### Step 4: Patient-Level Aggregation via Gated Attention MIL
Because weak interview-level labels apply to noisy $3.0\text{ s}$ clips, each speaker is modeled as a **bag of 25 clips**. A **Gated Attention MIL** pooling layer learns clip-level importance weights to focus on moments exhibiting depressive vocal cues, producing a single patient-level probability evaluated at a validation-calibrated decision threshold of **$\tau = 0.54$**.

---

## 4. Repository Structure

```text
language-agnostic-depression-detection/
├── extract_daic.py          # Unpacks raw DAIC-WOZ session archives into waveforms and transcripts
├── preprocess_daic.py       # Removes interviewer turns, slices 3.0 s windows, builds metadata.csv
├── verify_metadata.py       # Verifies zero patient ID leakage across train/val/test splits
├── dataset.py               # Extracts 3-channel CMN-Mel & 30-d prosody 25-clip bags (English)
├── train.py                 # Trains the two-stream Gated Attention MIL model
├── evaluate.py              # Evaluates the 42-patient English test split at tau = 0.54
├── dataset_italian.py       # Prepares 25-clip bags for Italian Androids-Corpus tasks
├── evaluate_italian.py      # Runs frozen zero-shot inference on Italian interview & reading tasks
├── explain.py               # Generates Grad-CAM spectrogram attributions & vocal-energy curves
├── output/
│   ├── daic_woz_best_model.pth                 # Locked English checkpoint used for all evaluations
│   ├── confusion_matrix.png                    # English patient-level confusion matrix
│   ├── loss_curve.png                          # Training & validation loss progression
│   ├── italian_interview_confusion_matrix.png  # Zero-shot Italian interview confusion matrix
│   ├── italian_reading_confusion_matrix.png    # Zero-shot Italian reading confusion matrix
│   └── gradcam_sample.png                      # Sample Grad-CAM & energy contour diagnostic
└── .gitignore               # Excludes restricted clinical audio files and registration documents
```

---

## 5. End-to-End Usage Workflow

### Prerequisites
* Python 3.9+
* PyTorch, Torchaudio, Librosa, NumPy, Pandas, Scikit-learn, Matplotlib

### Execution Pipeline

```bash
# 1. Extract and preprocess English DAIC-WOZ sessions (removes interviewer speech, slices 3.0 s clips)
python extract_daic.py
python preprocess_daic.py
python verify_metadata.py

# 2. Train the two-stream Gated Attention MIL network on English DAIC-WOZ
python train.py

# 3. Evaluate on the 42-patient held-out English test cohort (threshold tau = 0.54)
python evaluate.py

# 4. Run frozen zero-shot evaluation on Italian Androids-Corpus (Interview & Reading)
python evaluate_italian.py

# 5. Generate Grad-CAM spectrogram and vocal-energy explainability visualizations
python explain.py
```

---

## 6. Key Experimental Results

### English In-Domain Test (`DAIC-WOZ`, 42 Patients: 30 Normal, 12 Depressed; $\tau = 0.54$)

| Evaluation Level | Accuracy | Macro-F1 | UAR | AUROC | Depressed Recall | Normal Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Segment Level (1,050 clips) | 52.00% | 49.00% | 51.50% | --- | 50.00% | 53.00% |
| **Patient Level — Attention MIL (42 patients)** | **73.81%** | **67.07%** | **66.67%** | **68.33%** | **50.00% (6/12)** | **83.33% (25/30)** |

* **Gender Fairness (English):** Patient-level accuracy is **70.00%** for Male speakers (14/20) and **77.27%** for Female speakers (17/22), yielding a **7.27 percentage-point** subgroup gap.

### Frozen Zero-Shot Cross-Lingual Test (`Androids-Corpus`, Italian; $\tau = 0.54$)

| Metric | Interview — Strict Zero-Shot | Reading — Strict Zero-Shot |
| :--- | :---: | :---: |
| **Patient-Level AUROC** | **66.23%** | **56.86%** |
| Patient-Level Accuracy | 50.00% (58/116) | 54.46% (61/112) |
| Patient-Level UAR | 54.15% | 55.78% |
| Depressed Recall | 14.06% (9/64) | 18.97% (11/58) |
| Normal Specificity | 94.23% (49/52) | 92.59% (50/54) |
| Forward vs. Backward Cosine Sim. | 0.9999 | 0.9999 |
| Gender Subgroup Gap | 8.63% | 1.88% |

* **Key Findings:** Spontaneous Italian interviews preserve ranking performance at **66.23% AUROC** (within 2.10 points of English) with zero Italian training data, whereas scripted reading drops to **56.86% AUROC** because punctuation constrains natural hesitation pauses. Because native Italian speech exhibits wider baseline pitch expressiveness than American English, predicted probabilities shift downward relative to the fixed English $\tau = 0.54$ cutoff—highlighting the need for unsupervised target-cohort score calibration.

---

## 7. References

1. H. Kim, L. Jin, and E. Y. Kim, *"Efficient Depression Detection from Speech via Language-Independent Prompt-Driven Reprogramming,"* in Proc. IEEE ICASSP, 2026, pp. 14687–14691.
2. J. Gratch et al., *"The Distress Analysis Interview Corpus of human and computer interviews,"* in Proc. LREC, 2014, pp. 3123–3128.
3. M. Valstar et al., *"AVEC 2016: Depression, Mood, and Emotion Recognition Workshop and Challenge,"* in Proc. 6th Int. Workshop Audio/Visual Emotion Challenge, 2016, pp. 3–10.
4. K. Kroenke et al., *"The PHQ-8 as a measure of current depression in the general population,"* J. Affect. Disord., vol. 114, no. 1–3, pp. 163–173, 2009.
5. X. Chen and K. He, *"Exploring Simple Siamese Representation Learning,"* in Proc. IEEE/CVF CVPR, 2021, pp. 15750–15758.
6. M. Ilse, J. M. Tomczak, and M. Welling, *"Attention-based Deep Multiple Instance Learning,"* in Proc. ICML, 2018, pp. 2127–2136.
7. F. Tao, A. Esposito, and A. Vinciarelli, *"The Androids Corpus: A New Publicly Available Benchmark for Speech Based Depression Detection,"* in Proc. Interspeech, 2023, pp. 4149–4153.
8. H. Cai et al., *"MODMA dataset: a Multi-modal Open Dataset for Mental-disorder Analysis,"* arXiv:2002.09283, 2020.
