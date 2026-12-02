"""
Real-Time Inference Engine and Unity Avatar / Python Backend Integration Bridge
Processes video streams or live frames, extracts ARKit blendshapes for Unity avatar animation,
accumulates temporal facial dynamics, and predicts depression risk using the trained model.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import cv2
import joblib
import numpy as np
import pandas as pd

from src.config import (
    MODELS_DIR,
    DEPRESSION_THRESHOLD
)
from src.videoprocessor import VideoFeatureExtractor
from src.feature_engineering import compute_participant_features

logger = logging.getLogger("FacialPipeline.Inference")


class UnityFacialInferenceBridge:
    """
    Real-time bridge connecting video/camera frames to Unity Avatar animation
    and backend clinical depression assessment.
    """
    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        scaler_path: Optional[Union[str, Path]] = None,
        window_size_frames: int = 300  # ~10 seconds at 30 fps
    ):
        self.model_path = Path(model_path) if model_path else MODELS_DIR / "best_model.joblib"
        self.scaler_path = Path(scaler_path) if scaler_path else MODELS_DIR / "scaler.joblib"
        self.window_size_frames = window_size_frames

        if not self.model_path.exists() or not self.scaler_path.exists():
            raise FileNotFoundError(
                f"Trained model artifacts not found at {self.model_path} or {self.scaler_path}. "
                "Please run `python run_pipeline.py` first."
            )

        self.model = joblib.load(self.model_path)
        self.preprocessor = joblib.load(self.scaler_path)
        self.video_extractor = VideoFeatureExtractor()
        self.frame_buffer: List[Dict[str, float]] = []

        logger.info("Initialized UnityFacialInferenceBridge with trained model and preprocessor.")

    def process_live_frame(self, frame_bgr: np.ndarray, timestamp_ms: int = 0) -> Dict[str, Any]:
        """
        Processes a single video/camera frame:
        1. Extracts ARKit blendshapes and head pose.
        2. Formats animation payload for Unity Avatar SkinnedMeshRenderer.
        3. Updates sliding temporal buffer.
        4. When buffer is populated, estimates depression risk.
        """
        frame_data = self.video_extractor.process_frame(frame_bgr, timestamp_ms=timestamp_ms)
        frame_data["frame"] = len(self.frame_buffer) + 1
        self.frame_buffer.append(frame_data)

        if len(self.frame_buffer) > self.window_size_frames:
            self.frame_buffer.pop(0)

        # Prepare Unity Avatar Animation Packet
        unity_packet = {
            "timestamp": frame_data["timestamp"],
            "tracking_success": bool(frame_data["success"] == 1),
            "head_pose": {
                "pitch_rad": frame_data.get("Rx", 0.0),
                "yaw_rad": frame_data.get("Ry", 0.0),
                "roll_rad": frame_data.get("Rz", 0.0)
            },
            "action_units": {
                "AU01_inner_brow_raise": frame_data.get("AU01_r", 0.0),
                "AU04_brow_furrow": frame_data.get("AU04_r", 0.0),
                "AU12_smile": frame_data.get("AU12_r", 0.0),
                "AU15_frown": frame_data.get("AU15_r", 0.0),
                "AU25_lips_part": frame_data.get("AU25_r", 0.0),
                "AU45_blink": frame_data.get("AU45_c", 0.0)
            },
            "depression_assessment": None
        }

        # If sufficient temporal history has accumulated, compute clinical prediction
        if len(self.frame_buffer) >= 30:
            df_window = pd.DataFrame(self.frame_buffer)
            df_window["is_valid_face"] = df_window["success"]
            window_feats = compute_participant_features(df_window)

            # Convert to DataFrame matching training feature columns
            df_feat = pd.DataFrame([window_feats])
            try:
                X_proc = self.preprocessor.transform(df_feat)
                pred_binary = int(self.model.predict(X_proc)[0])
                prob = float(self.model.predict_proba(X_proc)[0, 1]) if hasattr(self.model, "predict_proba") else float(pred_binary)

                unity_packet["depression_assessment"] = {
                    "predicted_depression_binary": pred_binary,
                    "depression_probability": round(prob, 4),
                    "risk_category": "Elevated Risk" if prob >= 0.50 else "Low Risk",
                    "buffer_frames_analyzed": len(self.frame_buffer)
                }
            except Exception as e:
                logger.debug(f"Inference error during window evaluation: {e}")

        return unity_packet

    def predict_video_file(self, video_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Runs complete video analysis and outputs session-level assessment.
        """
        video_path = Path(video_path)
        logger.info(f"Analyzing video file for mental health behavioral markers: {video_path.name}")
        df_frames = self.video_extractor.process_video_file(video_path)
        df_frames["is_valid_face"] = df_frames["success"]

        feats = compute_participant_features(df_frames)
        df_feat = pd.DataFrame([feats])

        X_proc = self.preprocessor.transform(df_feat)
        pred_binary = int(self.model.predict(X_proc)[0])
        prob = float(self.model.predict_proba(X_proc)[0, 1]) if hasattr(self.model, "predict_proba") else float(pred_binary)

        result = {
            "video_file": video_path.name,
            "total_frames_extracted": len(df_frames),
            "valid_tracking_ratio": float((df_frames["success"] == 1).mean()),
            "predicted_depression_binary": pred_binary,
            "predicted_depression_probability": round(prob, 4),
            "clinical_interpretation": (
                "Participant exhibits facial behavioral patterns consistent with moderate-to-severe depression (PHQ-8 >= 10)."
                if pred_binary == 1
                else "Participant exhibits facial behavioral patterns within non-depressed reference range."
            ),
            "top_affective_metrics": {
                "smile_ratio": feats.get("smile_ratio", 0.0),
                "frown_ratio": feats.get("frown_ratio", 0.0),
                "frown_to_smile_ratio": feats.get("frown_to_smile_ratio", 0.0),
                "head_downward_tilt_ratio": feats.get("head_downward_tilt_ratio", 0.0),
                "head_stillness_ratio": feats.get("head_stillness_ratio", 0.0),
                "downward_gaze_ratio": feats.get("downward_gaze_ratio", 0.0)
            }
        }
        return result
