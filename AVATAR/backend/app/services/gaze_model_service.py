import sys
import logging
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)

GAZE_FEATURE_COLUMNS = [
    "valid_frame_ratio",
    "mean_deviation_deg",
    "std_deviation_deg",
    "mean_gaze_confidence",
    "fraction_above_5_deg",
    "fraction_above_10_deg",
    "fraction_above_15_deg",
    "mean_head_rx",
    "std_head_rx",
    "mean_head_ry",
    "std_head_ry",
    "mean_head_rz",
    "std_head_rz",
    "interviewer_speaking",
    "participant_speaking",
    "any_transcript_overlap"
]

class GazeModelService:
    def __init__(self):
        self.gaze_dir = settings.GAZE_MODEL_DIR
        self.model_v1_path = self.gaze_dir / "models" / "nova_gaze_baseline.joblib"
        self.model_v2_path = self.gaze_dir / "models" / "nova_gaze_v2.joblib"
        self.metrics_path = self.gaze_dir / "results" / "gaze_baseline_metrics.json"
        
        self.model = None          # V1 baseline
        self.model_v2 = None       # V2 participant-level model
        self.is_loaded = False
        self.is_v2_loaded = False
        self._v2_extractor = None

        self._load_models()

    def _load_models(self):
        # 1. Load V1 baseline model
        if self.model_v1_path.exists():
            try:
                self.model = joblib.load(self.model_v1_path)
                if self.model is not None and hasattr(self.model, "steps"):
                    for _, step in self.model.steps:
                        if hasattr(step, "predict") and not hasattr(step, "multi_class"):
                            step.multi_class = "auto"
                self.is_loaded = self.model is not None
                logger.info(f"[GAZE_MODEL] Loaded baseline model from {self.model_v1_path}")
            except Exception as e:
                logger.warning(f"[GAZE_MODEL] Could not load V1 baseline model: {e}")
                self.model = None
                self.is_loaded = False
        else:
            logger.info(f"[GAZE_MODEL] Artifact not found at {self.model_v1_path}")

        # 2. Load V2 model and feature engineering pipeline
        if self.model_v2_path.exists():
            try:
                self.model_v2 = joblib.load(self.model_v2_path)
                self.is_v2_loaded = self.model_v2 is not None
                logger.info(f"[GAZE_MODEL] Loaded Gaze Model V2 from {self.model_v2_path}")

                src_dir = self.gaze_dir / "src"
                if str(src_dir) not in sys.path and src_dir.exists():
                    sys.path.insert(0, str(src_dir))

                try:
                    from train_gaze_v2 import extract_participant_features
                    self._v2_extractor = extract_participant_features
                    logger.info("[GAZE_MODEL] Successfully bound V2 extract_participant_features")
                except Exception as ex:
                    logger.warning(f"[GAZE_MODEL] Could not import train_gaze_v2: {ex}")
            except Exception as e:
                logger.warning(f"[GAZE_MODEL] Could not load V2 model: {e}")
                self.model_v2 = None
                self.is_v2_loaded = False

    def extract_features_from_temporal_df(self, df_windows: pd.DataFrame) -> Dict[str, float]:
        """
        Aggregates 5-second gaze window observations into session-level 16 gaze features.
        Matches train_gaze_baseline.py aggregation.
        """
        if df_windows.empty:
            return {f: 0.0 for f in GAZE_FEATURE_COLUMNS}

        feats = {}
        for col in GAZE_FEATURE_COLUMNS:
            if col == "valid_frame_ratio":
                feats[col] = float(df_windows[col].median()) if col in df_windows.columns else 1.0
            else:
                feats[col] = float(df_windows[col].mean()) if col in df_windows.columns else 0.0

        return feats

    def compute_window_features(
        self,
        gaze_x: np.ndarray,
        gaze_y: np.ndarray,
        confidence: np.ndarray,
        head_rx: np.ndarray,
        head_ry: np.ndarray,
        head_rz: np.ndarray,
        interviewer_speaking: bool = False,
        participant_speaking: bool = True
    ) -> Dict[str, float]:
        """
        Computes 16 gaze/head-pose features from raw gaze vectors and confidence.
        """
        if len(confidence) == 0:
            return {f: 0.0 for f in GAZE_FEATURE_COLUMNS}

        valid_mask = confidence > 0.5
        valid_ratio = float(np.mean(valid_mask))

        deviation_rad = np.sqrt(gaze_x**2 + gaze_y**2)
        deviation_deg = np.degrees(deviation_rad)

        valid_dev = deviation_deg[valid_mask] if np.any(valid_mask) else np.zeros(1)

        feats = {
            "valid_frame_ratio": valid_ratio,
            "mean_deviation_deg": float(np.mean(valid_dev)),
            "std_deviation_deg": float(np.std(valid_dev)),
            "mean_gaze_confidence": float(np.mean(confidence)),
            "fraction_above_5_deg": float(np.mean(valid_dev > 5.0)),
            "fraction_above_10_deg": float(np.mean(valid_dev > 10.0)),
            "fraction_above_15_deg": float(np.mean(valid_dev > 15.0)),
            "mean_head_rx": float(np.mean(head_rx)),
            "std_head_rx": float(np.std(head_rx)),
            "mean_head_ry": float(np.mean(head_ry)),
            "std_head_ry": float(np.std(head_ry)),
            "mean_head_rz": float(np.mean(head_rz)),
            "std_head_rz": float(np.std(head_rz)),
            "interviewer_speaking": 1.0 if interviewer_speaking else 0.0,
            "participant_speaking": 1.0 if participant_speaking else 0.0,
            "any_transcript_overlap": 1.0 if (interviewer_speaking and participant_speaking) else 0.0
        }
        return feats

    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Executes inference on 16 gaze features using baseline model.
        """
        if not self.is_loaded or self.model is None:
            self._load_models()

        if not self.is_loaded or self.model is None:
            return {
                "available": False,
                "status": "model_not_loaded",
                "prediction_binary": None,
                "probability": None,
                "feature_count": len(features),
                "model_version": "nova_gaze_baseline_v1"
            }

        try:
            df = pd.DataFrame([features])[GAZE_FEATURE_COLUMNS]
            pred = int(self.model.predict(df)[0])
            prob = None
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(df)[0]
                prob = float(probs[1]) if len(probs) > 1 else float(probs[0])

            return {
                "available": True,
                "status": "success",
                "prediction_binary": pred,
                "probability": round(prob, 4) if prob is not None else None,
                "feature_count": len(GAZE_FEATURE_COLUMNS),
                "model_version": "nova_gaze_baseline_v1"
            }
        except Exception as e:
            logger.error(f"[GAZE_MODEL] Inference failed: {e}")
            return {
                "available": False,
                "status": f"inference_error: {str(e)}",
                "prediction_binary": None,
                "probability": None,
                "feature_count": len(features),
                "model_version": "nova_gaze_baseline_v1"
            }

    def predict_participant_v2(
        self,
        df_windows: pd.DataFrame,
        participant_id: str = "P_LIVE",
        threshold: float = 0.5,
        is_provisional: bool = False
    ) -> Dict[str, Any]:
        """
        Executes Gaze Model V2 participant-level inference.
        Uses exact feature engineering from train_gaze_v2.py over window-level data.
        """
        if not self.is_v2_loaded or self.model_v2 is None:
            self._load_models()

        if not self.is_v2_loaded or self.model_v2 is None or self._v2_extractor is None:
            return {
                "available": False,
                "status": "v2_model_or_extractor_unavailable",
                "prediction_binary": None,
                "probability": None,
                "model_version": "nova_gaze_v2",
                "is_provisional": is_provisional,
                "note": "Gaze Model V2 requires loaded artifact and train_gaze_v2 extractor."
            }

        if df_windows.empty:
            return {
                "available": False,
                "status": "insufficient_gaze_windows",
                "prediction_binary": None,
                "probability": None,
                "model_version": "nova_gaze_v2",
                "is_provisional": is_provisional,
                "note": "No valid gaze windows observed yet."
            }

        try:
            # Ensure participant_id and window_start columns
            df_copy = df_windows.copy()
            if "participant_id" not in df_copy.columns:
                df_copy["participant_id"] = participant_id
            if "window_start" not in df_copy.columns:
                df_copy["window_start"] = np.arange(len(df_copy)) * 5.0

            participant_feats_df = self._v2_extractor(df_copy)
            feature_cols = [c for c in participant_feats_df.columns if c not in ["participant_id", "PHQ8_Binary", "PHQ8_Score"]]

            X = participant_feats_df[feature_cols]
            probs = self.model_v2.predict_proba(X)[0]
            prob_1 = float(probs[1]) if len(probs) > 1 else float(probs[0])
            pred_binary = int(prob_1 >= threshold)

            return {
                "available": True,
                "status": "success",
                "prediction_binary": pred_binary,
                "probability": round(prob_1, 4),
                "threshold_used": threshold,
                "feature_count": len(feature_cols),
                "model_version": "nova_gaze_v2",
                "is_provisional": is_provisional,
                "note": "Provisional real-time estimate based on available windows" if is_provisional else "Final session assessment"
            }
        except Exception as e:
            logger.error(f"[GAZE_MODEL_V2] Inference failed: {e}", exc_info=True)
            return {
                "available": False,
                "status": f"v2_inference_error: {str(e)}",
                "prediction_binary": None,
                "probability": None,
                "model_version": "nova_gaze_v2",
                "is_provisional": is_provisional
            }

gaze_model_service = GazeModelService()
