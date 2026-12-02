import sys
import json
import logging
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any

from app.config import settings

logger = logging.getLogger(__name__)

# Fallback default 35 features if metadata JSON is not read
DEFAULT_FACE_FEATURES = [
    "AU01_r_mean", "AU01_r_std", "AU01_r_p90", "AU01_r_active_ratio",
    "AU02_r_std", "AU02_r_max", "AU05_r_std", "AU05_r_vel_std",
    "AU06_r_max", "AU09_r_vel_std", "AU10_r_mean", "AU10_r_std",
    "AU10_r_max", "AU10_r_vel_std", "AU12_r_std", "AU12_r_p90",
    "AU12_r_max", "AU12_r_active_ratio", "AU14_r_mean", "AU14_r_std",
    "AU14_r_max", "AU14_r_vel_std", "AU15_r_std", "AU17_r_std",
    "AU20_r_max", "AU25_r_std", "AU25_r_max", "AU26_r_std",
    "AU04_c_mean", "AU12_c_mean", "AU15_c_mean", "AU45_c_mean",
    "AU45_blink_rate", "pitch_std", "yaw_std"
]

class FaceModelService:
    def __init__(self):
        self.face_dir = settings.FACE_MODEL_DIR
        self.model_path = self.face_dir / "models" / "best_model.joblib"
        self.scaler_path = self.face_dir / "models" / "scaler.joblib"
        self.metadata_path = self.face_dir / "models" / "model_metadata.json"
        
        self.model = None
        self.scaler = None
        self.selected_features = DEFAULT_FACE_FEATURES
        self.is_loaded = False
        
        self._load_model()

    def _load_model(self):
        # Insert Face Model path into sys.path to allow unpickling PreprocessingPipeline
        if str(self.face_dir) not in sys.path and self.face_dir.exists():
            sys.path.insert(0, str(self.face_dir))

        if self.metadata_path.exists():
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    if "selected_features" in meta and len(meta["selected_features"]) > 0:
                        self.selected_features = meta["selected_features"]
            except Exception as e:
                logger.warning(f"[FACE_MODEL] Could not read metadata from {self.metadata_path}: {e}")

        if self.model_path.exists() and self.scaler_path.exists():
            try:
                self.model = joblib.load(self.model_path)
                self.scaler = joblib.load(self.scaler_path)
                
                # sklearn 1.6+ compatibility patch for unpickled estimators
                if hasattr(self.model, "steps"):
                    for _, step in self.model.steps:
                        if not hasattr(step, "multi_class"):
                            step.multi_class = "auto"
                elif not hasattr(self.model, "multi_class"):
                    self.model.multi_class = "auto"

                self.is_loaded = True
                logger.info(f"[FACE_MODEL] Loaded face classifier and scaler ({len(self.selected_features)} features)")
            except Exception as e:
                logger.warning(f"[FACE_MODEL] Error loading face model artifacts: {e}")
                self.is_loaded = False
        else:
            logger.info(f"[FACE_MODEL] Artifacts not found at {self.model_path}")

    def extract_features_from_temporal_df(self, df_frames: pd.DataFrame) -> Dict[str, float]:
        """
        Extracts participant/session-level facial dynamic features from raw frame observations.
        Matches feature_engineering.py in Nova_Face_Model.
        """
        if df_frames.empty:
            return {f: 0.0 for f in self.selected_features}

        # Ensure valid face flag
        valid_df = df_frames[df_frames.get("success", 1) == 1]
        if valid_df.empty:
            valid_df = df_frames

        feats = {}

        # 1. Action Units intensity statistics
        au_columns = [col for col in valid_df.columns if col.startswith("AU") and col.endswith("_r")]
        for au in au_columns:
            vals = valid_df[au].dropna().values
            if len(vals) == 0:
                vals = np.zeros(1)
            feats[f"{au}_mean"] = float(np.mean(vals))
            feats[f"{au}_std"] = float(np.std(vals))
            feats[f"{au}_p90"] = float(np.percentile(vals, 90))
            feats[f"{au}_max"] = float(np.max(vals))
            feats[f"{au}_active_ratio"] = float(np.mean(vals > 1.0))

            # Velocity
            if len(vals) > 1:
                vel = np.diff(vals)
                feats[f"{au}_vel_std"] = float(np.std(vel))
            else:
                feats[f"{au}_vel_std"] = 0.0

        # 2. Binary Action Units presence
        au_c_cols = [col for col in valid_df.columns if col.startswith("AU") and col.endswith("_c")]
        for au_c in au_c_cols:
            vals = valid_df[au_c].dropna().values
            feats[f"{au_c}_mean"] = float(np.mean(vals)) if len(vals) > 0 else 0.0

        # Blink rate (AU45_c)
        if "AU45_c" in valid_df.columns:
            blinks = valid_df["AU45_c"].values
            # Count transitions from 0 to 1
            blink_count = int(np.sum((blinks[:-1] == 0) & (blinks[1:] == 1))) if len(blinks) > 1 else 0
            feats["AU45_blink_rate"] = float(blink_count / (len(blinks) / 30.0 + 1e-6))
        else:
            feats["AU45_blink_rate"] = 0.0

        # 3. Head Pose dynamics
        for pose, label in [("Rx", "pitch"), ("Ry", "yaw"), ("Rz", "roll")]:
            if pose in valid_df.columns:
                p_vals = valid_df[pose].dropna().values
                feats[f"{label}_mean"] = float(np.mean(p_vals)) if len(p_vals) > 0 else 0.0
                feats[f"{label}_std"] = float(np.std(p_vals)) if len(p_vals) > 0 else 0.0
            else:
                feats[f"{label}_mean"] = 0.0
                feats[f"{label}_std"] = 0.0

        # Return dictionary aligned with selected_features
        aligned = {}
        for f in self.selected_features:
            aligned[f] = feats.get(f, 0.0)
        return aligned

    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Executes inference on 35 facial features.
        """
        if not self.is_loaded or self.model is None or self.scaler is None:
            self._load_model()

        if not self.is_loaded or self.model is None or self.scaler is None:
            return {
                "available": False,
                "status": "model_not_loaded",
                "prediction_binary": None,
                "probability": None,
                "feature_count": len(features),
                "model_version": "nova_face_baseline_v1"
            }

        try:
            df = pd.DataFrame([features])
            # Use scaler transform if available
            if hasattr(self.scaler, "transform"):
                X_proc = self.scaler.transform(df)
            else:
                X_proc = df

            pred = int(self.model.predict(X_proc)[0])
            prob = None
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(X_proc)[0]
                prob = float(probs[1]) if len(probs) > 1 else float(probs[0])

            return {
                "available": True,
                "status": "success",
                "prediction_binary": pred,
                "probability": round(prob, 4) if prob is not None else None,
                "feature_count": len(self.selected_features),
                "model_version": "nova_face_baseline_v1"
            }
        except Exception as e:
            logger.error(f"[FACE_MODEL] Inference failed: {e}")
            return {
                "available": False,
                "status": f"inference_error: {str(e)}",
                "prediction_binary": None,
                "probability": None,
                "feature_count": len(features),
                "model_version": "nova_face_baseline_v1"
            }

face_model_service = FaceModelService()
