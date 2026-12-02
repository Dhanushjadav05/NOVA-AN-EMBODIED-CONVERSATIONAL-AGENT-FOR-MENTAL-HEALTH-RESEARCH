# PROJECT STATUS — NOVA Multimodal Fusion & Adaptive Questioning System

**Project Title:** Multimodal Involuntary Biomarker Fusion for Objective Mental Health Research Using Facial, Ocular, and Acoustic Behavioral Features  
**Current Date:** 2026-10-09  
**Status:** **Fully Operational & Validated (All Tasks 1–9 Completed)**

---

## 1. Project Purpose & Architecture
NOVA is an embodied conversational research avatar designed to explore objective, non-invasive behavioral biomarkers in human-avatar research dialogues. The system integrates:
1. **Unity Avatar (Frontend)**: Ready Player Me character (Nova) with push-to-talk microphone capture (Space bar), dynamic speech playback, blendshape viseme lip-sync, facial animation, and session lifecycle controls ("End Session & View Report", "Open Session Report", "New Session").
2. **FastAPI Backend**: Orchestrates speech-to-text (Groq Whisper), conversational AI reasoning (Groq LLaMA `openai/gpt-oss-120b`), text-to-speech (Edge TTS `en-US-AvaNeural`), multimodal behavioral extraction, PyTorch Multimodal Fusion Transformer, RL question selection, and automated HTML report generation.
3. **Audio Behavioral Model**: 64 acoustic features (RMS, ZCR, Spectral Centroid, Bandwidth, Rolloff, 13 MFCC means & stds) across 5-second window aggregations (`nova_audio_baseline.joblib`).
4. **Facial Expression Model**: MediaPipe + FACS Action Units extracting 35 selected AU and head-pose dynamic features (`best_model.joblib`, `scaler.joblib`).
5. **Gaze & Head-Pose Model**: 16 gaze deviation, gaze confidence, head orientation, and speech-overlap features (`nova_gaze_baseline.joblib`).
6. **Multimodal Fusion Transformer**: PyTorch-based projection (64D) and 2-layer Transformer Encoder (`d_model=64, nhead=4`) integrating acoustic, facial, and ocular representations into a fused embedding (`nova_fusion_transformer.pt`).
7. **Reinforcement Learning (RL) Policy**: Adaptive research-question selector operating over an approved 10-question bank across 5 core topics, guided by a 6-component reward function and strict safety layer (`nova_rl_q_table.json`).
8. **Session Report Generator**: Standalone, local HTML report generated automatically upon session completion displaying session timeline, modality features, Fusion Transformer embeddings, and chronological RL decision records (`results/sessions/<session_id>/report.html`).

---

## 2. Actual Project Paths

| Component | Filesystem Path | Key Files |
|---|---|---|
| **Audio Model** | `C:\Users\dhanu\OneDrive\Documents\NOVA_Audio_Model` | `models\nova_audio_baseline.joblib`, `data\features\train_participant_features.csv`, `data\features\development_participant_features.csv` |
| **Face Model** | `C:\Users\dhanu\OneDrive\Documents\Nova_Face_Model\Nova Face Model` | `models\best_model.joblib`, `models\scaler.joblib`, `models\face_landmarker.task`, `models\model_metadata.json` |
| **Gaze Model** | `C:\Users\dhanu\OneDrive\Documents\NOVA_Gaze_Model` | `models\nova_gaze_baseline.joblib`, `data\features\gaze_windows_train.csv`, `data\features\gaze_windows_development.csv` |
| **Fusion Transformer** | `C:\Users\dhanu\AVATAR\backend\data\models` | `nova_fusion_transformer.pt`, `fusion_metadata.json` |
| **RL Policy** | `C:\Users\dhanu\AVATAR\backend\data\models` | `nova_rl_q_table.json` |
| **Unity Avatar** | `C:\Users\dhanu\AVATAR` | `Assets\Scenes\SampleScene.unity`, `Assets\scripts\ConversationController.cs`, `Assets\scripts\WebcamManager.cs`, `Assets\scripts\ApiClient.cs`, `Assets\scripts\AudioPlaybackManager.cs`, `Assets\scripts\MicrophoneRecorder.cs` |
| **Python Backend** | `C:\Users\dhanu\AVATAR\backend` | `app\main.py`, `app\config.py`, `app\database.py`, `app\models.py`, `app\schemas.py`, `app\services\camera_service.py`, `app\services\` |
| **Session Results** | `C:\Users\dhanu\AVATAR\backend\results\sessions` | `index.html`, `<session_id>\report.html`, `<session_id>\session.json`, `<session_id>\turns.json`, `<session_id>\fusion_results.json`, `<session_id>\rl_history.json`, `<session_id>\camera\` |

---

## 3. Backend API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | System health and provider availability summary |
| `GET` | `/health/providers` | Diagnostic non-destructive provider check |
| `POST` | `/session/start` | Starts a research session with optional participant ID & metadata |
| `POST` | `/session/{session_id}/camera/frame` | Ingests sampled JPEG webcam frame during active session |
| `GET` | `/session/{session_id}/camera/status` | Inquires current camera buffer count and status |
| `POST` | `/session/end` | Finalizes session, triggers 3-modality fusion, logs RL rewards, and generates standalone HTML report |
| `POST` | `/chat/audio` | Processes user speech turn (WAV upload -> STT -> RL guidance -> LLM -> TTS -> Visemes) |
| `GET` | `/session/{session_id}` | Retrieves session metadata and turn counts |
| `GET` | `/session/{session_id}/turns` | Retrieves all conversation turns and asset URLs |
| `GET` | `/session/{session_id}/report` | Retrieves compiled HTML report path & status |
| `GET` | `/results/...` | Static mount serving session HTML reports and artifacts |
| `GET` | `/audio/...` | Static 16-bit PCM WAV audio mount |
| `GET` | `/lip-sync/...` | Static viseme JSON cues mount |

---

## 4. Modality Models & Preprocessing Summary

### A. Audio Model
- **Model**: Scikit-Learn Pipeline (`SimpleImputer(median)` -> `StandardScaler` -> `LogisticRegression(class_weight='balanced')`).
- **Features (64)**: 5s segment aggregated RMS, ZCR, Spectral Centroid, Bandwidth, Rolloff, and 13 MFCC mean/std stats (`rms_mean_overall_mean`, ..., `mfcc_13_std_overall_std`).
- **Input Dimension**: `(N, 64)`.
- **Benchmark Dev Metrics**: Accuracy: 0.600, Balanced Accuracy: 0.598, F1 Class 1: 0.571, AUROC: 0.536 (15 dev participants).
- **Service**: `app.services.audio_model_service.AudioModelService`.

### B. Facial Expression Model
- **Model**: Scikit-Learn / Joblib Pipeline with `SelectKBest(k=35)` and classifier (`best_model.joblib`).
- **Landmarker**: MediaPipe `face_landmarker.task` mapping to ARKit blendshapes and FACS Action Units (`AU01`, `AU02`, `AU04`, `AU06`, `AU12`, `AU15`, `AU25`, `AU45`, etc.).
- **Features (35)**: Selected temporal statistics (`AU01_r_mean`, `AU01_r_std`, `AU01_r_p90`, `AU01_r_active_ratio`, `AU02_r_std`, `AU02_r_max`, `AU05_r_std`, etc.).
- **Input Dimension**: `(N, 35)`.
- **Service**: `app.services.face_model_service.FaceModelService`.

### C. Gaze & Head-Pose Model
- **Model**: Scikit-Learn Pipeline (`SimpleImputer(median)` -> `StandardScaler` -> `LogisticRegression(class_weight='balanced')`).
- **Features (16)**: `['valid_frame_ratio', 'mean_deviation_deg', 'std_deviation_deg', 'mean_gaze_confidence', 'fraction_above_5_deg', 'fraction_above_10_deg', 'fraction_above_15_deg', 'mean_head_rx', 'std_head_rx', 'mean_head_ry', 'std_head_ry', 'mean_head_rz', 'std_head_rz', 'interviewer_speaking', 'participant_speaking', 'any_transcript_overlap']`.
- **Input Dimension**: `(N, 16)`.
- **Benchmark Dev Metrics**: Accuracy: 0.533, Balanced Accuracy: 0.518, F1 Class 1: 0.364, AUROC: 0.411 (15 dev participants).
- **Service**: `app.services.gaze_model_service.GazeModelService`.

---

## 5. Multimodal Fusion Transformer Status
- **Architecture**:
  - Modality Linear Projections: Audio (64 -> 64), Face (35 -> 64), Gaze (16 -> 64)
  - Modality Type Embeddings: Learned 64D vectors for Audio, Face, and Gaze tokens
  - Transformer Encoder: 2 layers, 4 attention heads, $d_{model}=64$, $d_{ff}=128$, Dropout=0.1
  - Masking: Dynamic key padding masks for missing/unobserved modalities
  - Heads: 64D Fused Representation Head + 2-Class Research Logits Head
- **Training**: Aligned 48 training participants across all 3 modalities.
- **Evaluation (15 Held-out Dev Participants, 0 Data Leakage)**:
  - **Accuracy**: **0.6667** (vs Audio baseline 0.600, Gaze baseline 0.533)
  - **Balanced Accuracy**: **0.6696**
  - **F1 Class 1**: **0.6667**
  - **AUROC**: **0.7143** (vs Audio baseline 0.536, Gaze baseline 0.411)
- **Checkpoint**: `backend/data/models/nova_fusion_transformer.pt`
- **Service**: `app.services.fusion_transformer_service.FusionTransformerService`

---

## 6. RL Adaptive Question Selection Status
- **Question Bank**: 10 reviewed, non-clinical research questions across 5 core topics (`T1_WELLBEING`, `T2_SLEEP_ENERGY`, `T3_SOCIAL_ENGAGEMENT`, `T4_COGNITIVE_EFFORT`, `T5_STRESS_COPING`).
- **Safety Layer**: Strictly validates that chosen questions match approved question IDs and explicitly forbids clinical diagnostic claims.
- **Reward Formulation**:
  $$R = \text{InfoGain} + \text{TopicCoverage} + \text{Engagement} - \text{RepetitionPenalty} - \text{IrrelevancePenalty} - \text{SafetyPenalty}$$
- **Policy**: Trained Tabular Q-Learning Agent with fixed-question baseline fallback.
- **Checkpoint**: `backend/data/models/nova_rl_q_table.json`
- **Service**: `app.services.rl_question_service.RLQuestionService`

---

## 7. Session Report Generation Status
- Standalone local HTML reports compiled upon `POST /session/end`.
- Location: `backend/results/sessions/<session_id>/report.html`.
- Associated artifacts:
  - `session.json` (Session metadata and timing)
  - `turns.json` (Full turn transcripts, speech timings, and viseme metadata)
  - `audio_features.csv` (Extracted 64D acoustic features)
  - `fusion_results.json` (64D fused embeddings, modality tracking, and research probabilities)
  - `rl_history.json` (Chronological question selections, topics, and reward breakdowns)
  - `processing_log.json` (Stage latencies and model execution statuses)
  - `index.html` (Index of all completed research sessions)

---

## 8. How to Run Backend and Unity

```powershell
# 1. Start Python FastAPI Backend Server
cd C:\Users\dhanu\AVATAR\backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 2. Run Comprehensive Test Suite (11 Tests)
python -m pytest tests/ -v

# 3. Start Unity Avatar Scene
# Open Unity Hub -> Project C:\Users\dhanu\AVATAR -> Open SampleScene.unity -> Click Play
# - Hold SPACE to record speech
# - Release SPACE to receive Nova's spoken response
# - Click "⏹ End Session & View Report" to finalize and inspect results in browser
```

---

## 9. Current Known Issues
- None. All 11 unit/integration test suites and end-to-end session tests pass with 0 failures.

---

## 10. Next Tasks
- All core objectives and acceptance criteria completed. The system is ready for live research participant trials.

