# Missing Evidence and Experimental Gaps Audit

This document records components, artifacts, and experiments that could not be fully evaluated due to missing data, uncomputed metrics, or architectural limitations.

## 1. Dynamic Cross-Modal Attention Weights
- **Status:** Architectural limitation and UI fallback.
- **Evidence:** `dashboard/src/components/retro/HomeConsoleView.tsx` defines static state `{ text: 0.25, voice: 0.25, face: 0.25, gaze: 0.25 }`. The backend PyTorch `MultimodalFusionTransformer` encodes tokens via `nn.TransformerEncoder` and applies mean pooling over valid modalities without returning the $(3 	imes 3)$ self-attention weight matrix.
- **Requirement to Produce:** Modify `MultimodalFusionTransformer` to employ custom `nn.MultiheadAttention` layers with `need_weights=True`, extract the turn-level attention tensor, and return it in the JSON response of `fusion_service.fuse()`.

## 2. Text-Based Biomarker NLP Model
- **Status:** Missing / Unimplemented.
- **Evidence:** The current platform extracts user speech transcripts using Whisper STT and generates responses using Google Gemini LLM / Ollama, but has no separately trained classification model (e.g., Clinical-BERT or fine-tuned RoBERTa) predicting PHQ-8 or anxiety scores from language semantics.
- **Requirement to Produce:** Fine-tune a transformer language model on DAIC-WOZ participant transcripts and save a serialized checkpoint in `backend/data/models/`.

## 3. Full Tri-Modal Synchronized Test Partition
- **Status:** Data limitation.
- **Evidence:** While all 34 held-out development participants have tabular Audio and Gaze features, only 15 development participants had co-located raw facial OpenFace CLNF files available in local storage. On the official test partition (N=47), only facial features were processed; test audio WAVs and gaze files were not unpacked.
- **Requirement to Produce:** Complete unpacking and feature extraction across the remaining 32 test partition audio and gaze archives.

## 4. Longitudinal Intra-Participant Trajectories
- **Status:** Cohort dataset limitation.
- **Evidence:** The DAIC-WOZ / AVEC 2017 dataset consists of single-session clinical interviews per participant. No longitudinal multi-week or multi-session recordings exist for the same individual.
- **Requirement to Produce:** Longitudinal clinical trial protocol tracking participants across repeated interviews at 2-week intervals.
