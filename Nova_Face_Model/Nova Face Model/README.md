# Facial Expression & Facial Behavior ML Pipeline for Mental Health Research

An automated, end-to-end Machine Learning pipeline for extracting facial expressions, Action Units (FACS), and behavioral dynamics from clinical video recordings, training predictive models for depression risk assessment (PHQ-8), and providing real-time streaming integration with Unity avatars and Python backends.

---

## 1. Overview & Architecture

This repository implements a production-grade facial behavioral analysis pipeline designed for multimodal mental health research (complementing automated audio and speech pipelines).

```
Nova Face Model/
├── data/
│   ├── raw/                 # Downloaded participant facial behavior files (AUs, pose, gaze)
│   ├── splits/              # Official DAIC-WOZ AVEC 2017 partition CSVs & documentation
│   ├── features/            # Extracted participant-level feature matrices & metadata
│   └── sample_videos/       # Test videos for smoke testing and inference verification
├── models/
│   ├── best_model.joblib    # Best-performing trained classifier
│   ├── scaler.joblib        # Preprocessing pipeline (SimpleImputer + StandardScaler + SelectKBest)
│   ├── model_metadata.json  # Architecture details, selected biomarkers, and validation metrics
│   ├── face_landmarker.task # MediaPipe FaceLandmarker task asset
│   └── baseline_models/     # Logistic Regression, SVM, Random Forest, Gradient Boosting, MLP
├── results/
│   ├── evaluation_report.json     # Quantitative validation metrics
│   ├── confusion_matrix.png       # Publication-ready confusion matrix visualization
│   ├── roc_curve.png              # ROC curve and AUC plot
│   ├── feature_importance.png     # Top facial behavioral predictors
│   ├── participant_predictions.csv# Participant-by-participant predictions and probabilities
│   └── pipeline_summary.md        # Scientific audit report
├── src/
│   ├── config.py            # Global paths, constants, and hyperparameters
│   ├── downloader.py        # Selective range-request DAIC-WOZ downloader
│   ├── videoprocessor.py    # MediaPipe FaceLandmarker 3D engine & synthetic video generator
│   ├── extractor.py         # OpenFace CLNF multi-modal parser & synchronizer
│   ├── feature_engineering.py # Affective, kinematic, and oculomotor feature engineering
│   ├── dataset.py           # Split loader, leakage prevention, and caching
│   ├── models.py            # Baseline models and PyTorch MLP classifier
│   ├── evaluate.py          # Metric computation and visualization
│   └── inference.py         # Unity avatar animation bridge and real-time inference
├── tests/
│   └── test_smoke.py        # End-to-end smoke test verification suite
├── requirements.txt         # Pinned Python dependencies
├── run_pipeline.py          # Master one-command automated pipeline entrypoint
└── README.md                # Project documentation
```

---

## 2. Installation & Quickstart

### Prerequisites
- Python 3.10, 3.11, or 3.12 (Tested on Python 3.12 on Windows)
- Virtual environment (recommended)

### Installation
```powershell
pip install -r requirements.txt
```

### One-Command Pipeline Execution
To run the full automated workflow (downloads 50 participants initially, runs smoke test, extracts features, trains models, evaluates on held-out development set, and saves all artifacts):

```powershell
python run_pipeline.py
```

---

## 3. Command-Line Options

The pipeline supports modular execution stages:

| Argument | Description |
| :--- | :--- |
| `python run_pipeline.py` | Complete end-to-end execution with default 50 participants. |
| `--num-participants N` | Number of participants to download/process (e.g. `--num-participants 50`). Set to `-1` for all. |
| `--smoke-test` | Run only the video and participant smoke test verification suite. |
| `--skip-smoke-test` | Skip the smoke test step during the full pipeline run. |
| `--download-only` | Download and cache participant files without running feature extraction or training. |
| `--extract-only` | Extract and cache participant-level feature representations without training. |
| `--train-only` | Train and evaluate models using existing cached feature representations. |
| `--force-download` | Re-download files even if already present in `data/raw/`. |
| `--force-extract` | Re-compute feature extraction even if cached in `data/features/`. |

---

## 4. Key Pipeline Stages

### Stage 1: Dataset Download Automation
- Uses **HTTP Range Requests** to inspect remote ZIP archives on the DAIC-WOZ server and extract **only** the required facial behavior files (`_CLNF_AUs`, `_CLNF_pose`, `_CLNF_gaze`, `_TRANSCRIPT`).
- Skips massive 300MB HOG descriptors and audio recordings when only facial data is needed, reducing total download size from ~16.5 GB down to ~120 MB for 50 participants.
- Incorporates rate-limiting protection, randomized exponential backoff, and local caching.

### Stage 2: Facial Feature Extraction
- **MediaPipe FaceLandmarker**: Tracks 478 3D facial landmarks, head pose Euler angles (Pitch, Yaw, Roll), and 52 FACS/ARKit blendshapes directly from video files or webcam streams.
- **OpenFace CLNF Parser**: Synchronizes frame-level Action Units (AU01 through AU45), 3D head position and rotation, and 3D eye gaze vectors.
- Filters untracked or low-confidence frames (`confidence < 0.65` or `success == 0`).

### Stage 3: Feature Engineering & Biomarker Modeling
Extracts 128 high-level behavioral markers across clinical dimensions:
1. **Positive Affect / Smiling:** AU12 mean, intensity peak, active ratio, and Duchenne smile co-activation (AU12 + AU06).
2. **Negative Affect & Sadness:** AU15 (frown) mean, ratio, and AU04 (brow furrowing) persistence.
3. **Affective Balance:** Ratio of frowning to smiling frequency.
4. **Flat Affect Index:** Global variance across all Action Units over the session.
5. **Head Kinematics:** Downward head tilt ratio (`Rx < -0.08 rad`), angular velocity, and psychomotor stillness ratio.
6. **Oculomotor & Gaze Dynamics:** Downward gaze direction ratio, gaze aversion from conversational center, and spontaneous blink rate per minute (AU45).

### Stage 4: Leakage-Free Model Training & Evaluation
- Preprocessing (median imputation, standardization, and feature selection) is fitted **strictly on the training split**.
- Models evaluated:
  - **Logistic Regression** (L2 regularized, balanced class weights)
  - **Support Vector Machine (SVM)** (RBF kernel, balanced class weights)
  - **Random Forest Classifier** (ensemble of regularized decision trees)
  - **Gradient Boosting Classifier**
  - **PyTorch Neural Network (MLP)** with weighted cross-entropy loss
- Evaluated on the official held-out development set (`dev_split_Depression_AVEC2017.csv`).

---

## 5. Unity Avatar & Real-Time Backend Integration

The pipeline includes `src/inference.py` designed for direct connection with Unity avatars:

```python
from src.inference import UnityFacialInferenceBridge
import cv2

bridge = UnityFacialInferenceBridge()

cap = cv2.VideoCapture(0) # Webcam feed
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Process frame and receive Unity packet
    packet = bridge.process_live_frame(frame)
    
    # packet["head_pose"]: pitch, yaw, roll for Unity head bone
    # packet["action_units"]: mapped blendshapes for Unity SkinnedMeshRenderer
    # packet["depression_assessment"]: rolling depression risk estimation
```

---

## 6. Scientific Validity & Ethical Guidelines

- **Clinical Target:** The target variable is `PHQ8_Binary` based on the standard clinical cutoff `PHQ-8 >= 10` (moderate-to-severe depression).
- **Domain Scope:** Predictions reflect depressive symptom risk as operationalized in the DAIC-WOZ semi-structured clinical interviews. They **must not** be claimed as automated diagnostics for PTSD, Generalized Anxiety Disorder, or other unrelated psychiatric conditions without separate validated annotations.
