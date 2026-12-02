# NOVA – An Embodied Conversational Agent for Mental Health Research

NOVA is an AI-powered embodied conversational agent designed to support mental health research through interactive conversations, multimodal behavioural analysis, and adaptive questioning. The system combines a virtual human avatar with machine learning models to study facial expressions, eye gaze, voice characteristics, and speech-related patterns.

## Overview

Traditional mental health assessments primarily depend on questionnaires and interviews. Although useful, these approaches may be limited by subjective responses and the difficulty of observing behavioural changes over time.

NOVA explores a multimodal approach by integrating different behavioural signals into a unified research platform. It provides an interactive virtual human interface and a researcher dashboard for reviewing collected session data.

## Objectives

- Develop an interactive virtual human avatar using Unity 3D.
- Capture facial, gaze, audio, and speech-related signals.
- Extract meaningful behavioural features using machine learning.
- Integrate multiple modalities using a Cross-Modal Transformer (CMT).
- Explore adaptive question selection using Reinforcement Learning.
- Maintain structured session records for research and analysis.
- Provide a researcher dashboard for reviewing sessions and model outputs.

## System Architecture

NOVA consists of the following major components:

1. **Unity 3D Avatar:** Provides an embodied conversational interface for user interaction.
2. **Python Backend:** Handles communication, processing, session management, and model integration.
3. **Audio Analysis:** Extracts acoustic features from microphone recordings.
4. **Facial Analysis:** Processes facial expressions and head-related behavioural features.
5. **Gaze Analysis:** Examines eye gaze and visual attention patterns.
6. **Multimodal Fusion:** Uses a Cross-Modal Transformer to combine information from different modalities.
7. **Adaptive Questioning:** Explores reinforcement learning for selecting questions from a predefined question bank.
8. **Researcher Dashboard:** Displays session information, analysis outputs, and research observations.

## Technologies Used

| Component | Technologies |
|---|---|
| Virtual Human | Unity 3D |
| Backend | Python, FastAPI |
| Frontend | React |
| Database | SQLite |
| Audio Processing | Python, acoustic feature extraction |
| Facial Analysis | Computer Vision, Machine Learning |
| Gaze Analysis | Computer Vision, Eye Tracking |
| Multimodal Fusion | Cross-Modal Transformer |
| Adaptive Questioning | Reinforcement Learning |
| Speech Processing | Speech Recognition |

## Model Evaluation

The individual modality models and multimodal fusion model were evaluated using available participant datasets.

### Transformer Fusion Results

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 66.67% |
| Balanced Accuracy | 66.96% |
| Precision | 60.00% |
| Recall | 75.00% |
| F1-Score | 66.67% |
| ROC-AUC | 0.7143 |

**Evaluation subset:** 15 participants.

These results are preliminary and exploratory. Performance requires further evaluation using larger and more diverse datasets.

## Project Structure

```text
NOVA/
│
├── AVATAR/
│   ├── backend/
│   └── dashboard/
│
├── NOVA_Audio_Model/
│
├── Nova_Face_Model/
│
├── NOVA_Gaze_Model/
│
├── README.md
└── .gitignore
```

*The structure may be updated as additional modules and documentation are integrated.*

## Installation and Execution

### Backend

```bash
cd AVATAR/backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Backend API documentation:

```text
http://localhost:8000/docs
```

### Dashboard

```bash
cd AVATAR/dashboard
npm install
npm run dev
```

Open the local development URL displayed in the terminal.

### Unity Application

Open the Unity project using Unity Hub and run the NOVA scene.

*Note: Configure the required environment variables, API credentials, model files, and dependencies before execution.*

## Research Scope and Limitations

NOVA is developed as a research and assessment support platform. It is not intended to independently diagnose mental health conditions or provide treatment.

The current evaluation is limited by participant sample sizes, class imbalance, and differences in dataset availability across modalities. Further testing, validation, and improvements in model generalisation are required.

## Future Enhancements

- Improve model performance using larger participant datasets.
- Enhance multimodal feature alignment and fusion.
- Improve adaptive questioning and reinforcement learning evaluation.
- Strengthen real-time behavioural analysis.
- Extend longitudinal research and session analysis capabilities.

## Team

Developed as an academic project by:

- Achyutha Sai
- Dhanush Jadav
- Siddhartha
- Tharun Kumar

**Project Guide:** Dr. Geetha Pawar

## Disclaimer

NOVA is intended strictly for academic and research purposes. Its outputs are experimental and should not be interpreted as clinical diagnoses or medical recommendations.
