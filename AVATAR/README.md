# NOVA: Multimodal Involuntary Biomarker Fusion Avatar System

**Project Title:** Multimodal Involuntary Biomarker Fusion for Objective Mental Health Research Using Facial, Ocular, and Acoustic Behavioral Features  
**Platform:** Unity 6 (URP) 3D Avatar Frontend + Python FastAPI Backend + PyTorch Multimodal Fusion Transformer + Reinforcement Learning Question Selection

---

## 1. System Architecture

```
[Unity 3D Avatar Frontend]
  │  (Press & Hold SPACE to Speak)
  ▼
[MicrophoneRecorder.cs] ──► Encodes 16-bit PCM WAV (16kHz Mono)
  │
  ▼ (POST /chat/audio)
[FastAPI Backend Orchestrator (app/main.py)]
  ├── 1. Groq Whisper (whisper-large-v3) ──► Automatic Speech Recognition (ASR)
  ├── 2. Multimodal Behavioral Feature Extraction:
  │      ├── Acoustic Baseline Model (64-dim OpenSMILE / Librosa features)
  │      ├── Facial Action Unit Model (35-dim MediaPipe / ARKit blendshapes)
  │      └── Gaze & Fixation Model (16-dim Eye tracking & pupil dynamics)
  ├── 3. PyTorch Multimodal Fusion Transformer (app/services/fusion_transformer_service.py):
  │      └── Cross-modal Multi-Head Self-Attention ──► Shared 64-dim Latent State & Biomarker Probabilities
  ├── 4. Reinforcement Learning Question Policy (app/services/rl_question_service.py):
  │      └── Adaptive Q-Table / Contextual Selector across 10 Validated Well-being Research Inquiries
  ├── 5. Groq LLaMA (openai/gpt-oss-120b) ──► Empathetic Conversational Response & Facial Cue Conditioning
  ├── 6. Edge TTS (en-US-AvaNeural) ──► High-Fidelity 24kHz Speech Synthesis
  └── 7. Rhubarb / Amplitude Lip-Sync ──► Phoneme Viseme Alignment
  │
  ▼
[SQLite DB & Artifact Storage] ──► backend/data/avatar.db & backend/results/sessions/<session_id>/
  │
  ▼ (POST /session/end)
[Automated Research Report Generator] ──► Interactive HTML Report with Radar Charts & Biomarker Breakdown
```

---

## 2. Directory Structure

```
AVATAR/
├── Assets/                        # Unity 3D Avatar Project (Unity 6 URP)
│   ├── Scenes/SampleScene.unity   # Primary interactive interview scene
│   └── Scripts/                   # C# Frontend orchestration scripts
│       ├── ConversationController.cs   # Turn coordinator, UI binding, Spacebar handling
│       ├── WebcamManager.cs            # Live webcam capture, preview, & frame sampling
│       ├── ApiClient.cs                # HTTP client for FastAPI REST endpoints
│       ├── MicrophoneRecorder.cs       # 16-bit PCM WAV microphone capture
│       ├── AudioPlaybackManager.cs     # WAV stream downloader and playback
│       ├── LipSync.cs                  # Real-time viseme blendshape driver
│       └── FacialExpressionController.cs # Dynamic emotional expression controller
├── backend/                       # Python FastAPI Backend
│   ├── app/
│   │   ├── main.py                # FastAPI app, CORS, static routes, lifecycle
│   │   ├── config.py              # Pydantic Settings and environment validation
│   │   ├── database.py            # SQLAlchemy database engine and SQLite initialization
│   │   ├── models.py              # Session and ConversationTurn ORM models
│   │   ├── schemas.py             # Request and response Pydantic schemas
│   │   ├── diagnostics.py         # System health & API diagnostic checker
│   │   └── services/              # Core application services
│   │       ├── camera_service.py              # Live webcam frame ingestion & MediaPipe
│   │       ├── speech_to_text.py              # Groq Whisper STT
│   │       ├── llm_service.py                 # Groq LLaMA reasoning engine
│   │       ├── tts_service.py                 # Edge TTS / ElevenLabs synthesis
│   │       ├── audio_model_service.py         # 64-dim Acoustic feature model
│   │       ├── face_model_service.py          # 35-dim Facial AU model
│   │       ├── gaze_model_service.py          # 16-dim Ocular gaze & head-pose model
│   │       ├── fusion_transformer_service.py  # PyTorch Cross-Modal Transformer
│   │       ├── rl_question_service.py         # Adaptive RL Question Selector
│   │       ├── report_generator_service.py    # Research HTML report generator
│   │       └── conversation_service.py        # Turn and session lifecycle coordinator
│   ├── data/
│   │   ├── models/                # Checkpoints (Fusion Transformer, RL Policy, Scalers)
│   │   └── avatar.db              # SQLite runtime database
│   ├── results/
│   │   └── sessions/              # Exported session JSON, turn audio, and HTML reports
│   ├── src/                       # Machine learning training pipelines
│   │   └── train_fusion_transformer.py # Transformer training with DAIC-WOZ synthetic generator
│   ├── tests/                     # Automated test suites (15/15 passing)
│   │   ├── test_camera_and_multimodal_session.py
│   │   ├── test_end_to_end_session.py
│   │   ├── test_fusion_transformer.py
│   │   ├── test_individual_models.py
│   │   └── test_rl_policy.py
│   ├── requirements.txt           # Python dependencies
│   ├── test_pipeline_validation.py # End-to-end integration test
│   └── test_strict_audit.py       # Strict audit verification script
├── .gitignore                     # Unified Git ignore rules (protects data/models/)
└── README.md                      # Primary project documentation
```

---

## 3. Quickstart Guide

### Prerequisites
- **Python**: 3.10, 3.11, 3.12, or 3.13 (Anaconda or virtual environment).
- **Unity**: Unity 6 (6000.x) with Universal Render Pipeline (URP).
- **Webcam**: Any standard USB / integrated webcam.
- **Microphone**: Any standard USB / integrated microphone.
- **API Keys**: Groq API key (free at [console.groq.com](https://console.groq.com/keys)).

### Step 1: Configure Environment
Create `backend/.env` (or verify existing):
```bash
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_CHAT_MODEL=openai/gpt-oss-120b
GROQ_STT_MODEL=whisper-large-v3
TTS_PROVIDER=edge-tts
EDGE_TTS_VOICE=en-US-AvaNeural
PIPELINE_STRICT_MODE=false
```

### Step 2: Launch the FastAPI Backend
Open a terminal in the `backend/` directory:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Verify the backend is live by opening [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) in your browser.

### Step 3: Run Diagnostics & Pipeline Test
```bash
# Diagnostic inspection
python -m app.diagnostics

# End-to-end automated pipeline test
python test_pipeline_validation.py

# Complete test suite (15/15 tests)
pytest tests/ -v
```

### Step 4: Launch Unity Frontend
1. Open the project in **Unity Hub** (version Unity 6 / 6000.x).
2. Open `Assets/Scenes/SampleScene.unity`.
3. Press the **Play** button in the Unity Editor.
4. The **Live Webcam Preview** window will appear in the top-left corner, showing your active camera feed, capture resolution, and status (`Active`).
5. Press and hold the **Space bar** on your keyboard, speak into your microphone, and release the Space bar when finished.
6. Nova will process your speech, extract involuntary multimodal biomarkers (Acoustic + Facial Action Units + Ocular Gaze), adaptively select the next research inquiry with RL, and respond with lip-synchronized voice audio and facial expressions.
7. When your research session concludes, click **End Session & View Report** to automatically generate and open the interactive HTML biomarker report.

---

## 4. Multimodal Biomarker Models & Checkpoints

| Modality | Extracted Features | Source / Checkpoint Path | Output Dimension |
|---|---|---|---|
| **Acoustic Model** | Pitch (F0), Jitter, Shimmer, Formants (F1-F4), MFCCs, Spectral Tilt, Energy | `NOVA_Audio_Model/models/nova_audio_baseline.joblib` | 64-dim |
| **Facial AU Model** | Action Units (AU01, AU04, AU12, AU15, AU45), Blink Rate, Head Yaw/Pitch/Roll | `Nova_Face_Model/Nova Face Model/models/best_model.joblib` | 35-dim |
| **Ocular Gaze Model** | Fixation Duration, Saccade Frequency, Pupil Dilation, Gaze Dispersion | `NOVA_Gaze_Model/models/nova_gaze_baseline.joblib` | 16-dim |
| **Fusion Transformer** | Cross-modal Self-Attention with missing modality attention masking | `backend/data/models/nova_fusion_transformer.pt` | 64-dim Latent Representation |
| **RL Question Policy** | Adaptive Q-learning over topic coverage, information gain, and safety constraints | `backend/data/models/nova_rl_policy.json` | Action from 10 Question Bank |

---

## 5. API Reference Summary

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health status and dynamic provider / model load verification. |
| `GET` | `/health/providers` | Detailed configuration status without consuming paid quota. |
| `POST` | `/session/start` | Initiates a new research session (`research_id`, `metadata`). |
| `POST` | `/session/{id}/camera/frame` | Ingests sampled JPEG webcam frame during active session. |
| `GET` | `/session/{id}/camera/status` | Returns current buffered frame count and camera status. |
| `POST` | `/chat/audio` | Processes user speech turn via multipart/form-data (`session_id`, `file`). |
| `POST` | `/session/end` | Finalizes session, aggregates 3-modality features, runs Fusion Transformer, and generates report. |
| `GET` | `/session/{id}/report` | Retrieves JSON metadata and relative URL for the session's HTML report. |
| `GET` | `/results/sessions/{id}/report.html` | Directly views the generated interactive session report. |
| `GET` | `/session/{id}/turns` | Returns historical turns, transcripts, biomarker metrics, and audio paths. |

