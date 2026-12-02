# NOVA — Multimodal Behavioral Fusion & Adaptive Research System

**Project Title:** Multimodal Involuntary Biomarker Fusion for Objective Mental Health Research Using Facial, Ocular, and Acoustic Behavioral Features.

NOVA is an embodied conversational research platform pairing a Unity 3D avatar (Nova) with a Python FastAPI backend to collect, synchronize, and analyze multimodal behavioral signals (acoustic, facial action units, ocular/gaze dynamics) during interactive research dialogues with reinforcement-learning question adaptation.

---

## Architecture Overview

```
 [ Unity 3D Avatar (Frontend) ]
        |  ▲  (WAV push-to-talk Space bar / Blendshapes / Visemes)
        ▼  |
 [ FastAPI Python Backend (Port 8000) ]
        ├── STT: Groq Whisper Large v3
        ├── RL Policy: Tabular Q-Learning (Approved 10-Question Pool)
        ├── Conversational LLM: Groq LLaMA (openai/gpt-oss-120b)
        ├── TTS & Visemes: Edge TTS (en-US-AvaNeural) + Rhubarb Lip-Sync
        ├── Modality Extractors:
        │     ├── Audio Model (64D Acoustic Features)
        │     ├── Face Model (35D FACS Action Units & Pose)
        │     └── Gaze Model (16D Ocular & Head Dynamics)
        ├── Multimodal Fusion Transformer (PyTorch 64D Cross-Modal Attention)
        ├── Persistence: SQLite (`backend/data/avatar.db`)
        └── Session Report Generator (`results/sessions/<session_id>/report.html`)
```

---

## Quickstart

### 1. Start the FastAPI Backend

```powershell
cd C:\Users\dhanu\AVATAR\backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Backend will be active at `http://localhost:8000`.

### 2. Run Unity Avatar

1. Open **Unity Hub** and load the project at `C:\Users\dhanu\AVATAR`.
2. Open `Assets/Scenes/SampleScene.unity`.
3. Press the **Play** button in Unity.
4. **Push-to-Talk Interaction**:
   - Hold the **Space bar** to speak into your microphone.
   - Release the **Space bar** to send audio to the backend.
   - Nova speaks and animates facial blendshapes in real time.
5. **Session Finalization**:
   - Click **"⏹ End Session & View Report"** on the right GUI panel.
   - Click **"📊 Open Session Report"** to immediately open the generated HTML report in your default web browser.

---

## Running the Automated Test Suite

To run all 11 unit, integration, and end-to-end session tests:

```powershell
cd C:\Users\dhanu\AVATAR\backend
python -m pytest tests/ -v
```

### Verified Test Suites:
- `tests/test_end_to_end_session.py`: Full multi-turn dialogue, session finalization, JSON artifact creation, and HTML report validation.
- `tests/test_fusion_transformer.py`: Multimodal Fusion Transformer forward pass, missing modality key masking, and PyTorch checkpoint validation.
- `tests/test_individual_models.py`: Independent extraction and inference for Audio (64D), Face (35D), and Gaze (16D) models.
- `tests/test_rl_policy.py`: Safety layer, 6-component reward function, fixed baseline comparison, and Q-learning simulation.

---

## Session Reports & Results

When a research session is finalized, all artifacts are saved to:
`C:\Users\dhanu\AVATAR\backend\results\sessions\<session_id>\`

- `report.html`: Standalone local HTML report with interactive dark theme, modality metric tables, PyTorch fused embeddings, and chronological RL decision records.
- `session.json`: Session timestamps and turn counts.
- `turns.json`: Full turn transcripts, timestamps, and viseme metadata.
- `audio_features.csv`: Extracted 64D acoustic features per turn.
- `fusion_results.json`: 64D fused embeddings, modality tracking, and research classification logits.
- `rl_history.json`: Chronological question selections, topic progression, and reward breakdown components.
- `processing_log.json`: Execution latencies and model execution statuses.
- `index.html`: Web index of all completed sessions.

---

## Research Disclaimer

NOVA is an academic affective computing research prototype designed to explore involuntary behavioral dynamics in human-avatar interaction. It does not provide medical or psychiatric diagnoses.
