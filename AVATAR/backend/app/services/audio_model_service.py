import logging
# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple

from app.config import settings

logger = logging.getLogger(__name__)

# The 64 acoustic feature column names expected by nova_audio_baseline.joblib
AUDIO_FEATURE_COLUMNS = [
    "rms_mean_overall_mean", "rms_mean_overall_std",
    "rms_std_overall_mean", "rms_std_overall_std",
    "zcr_mean_overall_mean", "zcr_mean_overall_std",
    "centroid_mean_overall_mean", "centroid_mean_overall_std",
    "bandwidth_mean_overall_mean", "bandwidth_mean_overall_std",
    "rolloff_mean_overall_mean", "rolloff_mean_overall_std"
]
for i in range(1, 14):
    AUDIO_FEATURE_COLUMNS.extend([
        f"mfcc_{i}_mean_overall_mean", f"mfcc_{i}_mean_overall_std",
        f"mfcc_{i}_std_overall_mean", f"mfcc_{i}_std_overall_std"
    ])

class AudioModelService:
    def __init__(self):
        self.model_path = settings.AUDIO_MODEL_DIR / "models" / "nova_audio_baseline.joblib"
        self.model = None
        self.is_loaded = False
        self._load_model()

    def _load_model(self):
        if self.model_path.exists():
            try:
                loaded_obj = joblib.load(self.model_path)
                if isinstance(loaded_obj, dict):
                    self.model = loaded_obj.get("model")
                    if "feature_columns" in loaded_obj:
                        self.feature_columns = loaded_obj["feature_columns"]
                else:
                    self.model = loaded_obj

                if self.model is not None and hasattr(self.model, "steps"):
                    for _, step in self.model.steps:
                        if hasattr(step, "predict") and not hasattr(step, "multi_class"):
                            step.multi_class = "auto"

                self.is_loaded = self.model is not None
                logger.info(f"[AUDIO_MODEL] Loaded baseline model pipeline from {self.model_path}")
            except Exception as e:
                logger.warning(f"[AUDIO_MODEL] Could not load audio model from {self.model_path}: {e}")
                self.model = None
                self.is_loaded = False
        else:
            logger.info(f"[AUDIO_MODEL] Model artifact not found at {self.model_path}")

    def extract_segment_features(self, audio: np.ndarray, sr: int = 16000, segment_seconds: float = 5.0) -> pd.DataFrame:
        """
        Extracts 5-second window acoustic features using librosa.
        Matches the exact feature extraction in NOVA_Audio_Model/src/extract_features.py.
        """
        # pyrefly: ignore [missing-import]
        import librosa

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        segment_length = int(segment_seconds * sr)
        rows = []

        if len(audio) < sr * 0.5:
            # Audio is too short for meaningful segmentation
            return pd.DataFrame()

        for start in range(0, len(audio), segment_length):
            segment = audio[start:start + segment_length]
            if len(segment) < sr * 0.5:
                continue

            # Core acoustic features
            rms = librosa.feature.rms(y=segment)[0]
            zcr = librosa.feature.zero_crossing_rate(y=segment)[0]
            centroid = librosa.feature.spectral_centroid(y=segment, sr=sr)[0]
            bandwidth = librosa.feature.spectral_bandwidth(y=segment, sr=sr)[0]
            rolloff = librosa.feature.spectral_rolloff(y=segment, sr=sr)[0]
            mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=13)

            feat = {
                "rms_mean": float(np.mean(rms)),
                "rms_std": float(np.std(rms)),
                "zero_crossing_rate_mean": float(np.mean(zcr)),
                "spectral_centroid_mean": float(np.mean(centroid)),
                "spectral_bandwidth_mean": float(np.mean(bandwidth)),
                "spectral_rolloff_mean": float(np.mean(rolloff)),
            }

            for j in range(13):
                feat[f"mfcc_{j + 1}_mean"] = float(np.mean(mfcc[j]))
                feat[f"mfcc_{j + 1}_std"] = float(np.std(mfcc[j]))

            rows.append(feat)

        return pd.DataFrame(rows)

    def aggregate_participant_features(self, df_segments: pd.DataFrame) -> Dict[str, float]:
        """
        Aggregates segment features into the 64 participant-level acoustic features.
        Matches the aggregation in NOVA_Audio_Model/src/run_pipeline.py.
        """
        if df_segments.empty:
            return {col: 0.0 for col in AUDIO_FEATURE_COLUMNS}

        feats = {}
        feats["rms_mean_overall_mean"] = float(df_segments["rms_mean"].mean())
        feats["rms_mean_overall_std"] = float(df_segments["rms_mean"].std(ddof=0) if len(df_segments) > 1 else 0.0)
        feats["rms_std_overall_mean"] = float(df_segments["rms_std"].mean())
        feats["rms_std_overall_std"] = float(df_segments["rms_std"].std(ddof=0) if len(df_segments) > 1 else 0.0)

        feats["zcr_mean_overall_mean"] = float(df_segments["zero_crossing_rate_mean"].mean())
        feats["zcr_mean_overall_std"] = float(df_segments["zero_crossing_rate_mean"].std(ddof=0) if len(df_segments) > 1 else 0.0)

        feats["centroid_mean_overall_mean"] = float(df_segments["spectral_centroid_mean"].mean())
        feats["centroid_mean_overall_std"] = float(df_segments["spectral_centroid_mean"].std(ddof=0) if len(df_segments) > 1 else 0.0)

        feats["bandwidth_mean_overall_mean"] = float(df_segments["spectral_bandwidth_mean"].mean())
        feats["bandwidth_mean_overall_std"] = float(df_segments["spectral_bandwidth_mean"].std(ddof=0) if len(df_segments) > 1 else 0.0)

        feats["rolloff_mean_overall_mean"] = float(df_segments["spectral_rolloff_mean"].mean())
        feats["rolloff_mean_overall_std"] = float(df_segments["spectral_rolloff_mean"].std(ddof=0) if len(df_segments) > 1 else 0.0)

        for j in range(1, 14):
            feats[f"mfcc_{j}_mean_overall_mean"] = float(df_segments[f"mfcc_{j}_mean"].mean())
            feats[f"mfcc_{j}_mean_overall_std"] = float(df_segments[f"mfcc_{j}_mean"].std(ddof=0) if len(df_segments) > 1 else 0.0)
            feats[f"mfcc_{j}_std_overall_mean"] = float(df_segments[f"mfcc_{j}_std"].mean())
            feats[f"mfcc_{j}_std_overall_std"] = float(df_segments[f"mfcc_{j}_std"].std(ddof=0) if len(df_segments) > 1 else 0.0)

        return feats

    def extract_from_wav(self, wav_path: Path) -> Tuple[Dict[str, float], int]:
        """
        Loads a WAV file and extracts the 64 acoustic features.
        Returns (features_dict, segment_count).
        """
        # pyrefly: ignore [missing-import]
        import soundfile as sf
        # pyrefly: ignore [missing-import]
        import librosa

        if not wav_path.exists():
            return {col: 0.0 for col in AUDIO_FEATURE_COLUMNS}, 0

        audio, sr = sf.read(str(wav_path), dtype="float32")
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            sr = 16000

        df_segments = self.extract_segment_features(audio, sr=sr, segment_seconds=5.0)
        features = self.aggregate_participant_features(df_segments)
        return features, len(df_segments)

    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """
        Executes inference using the trained baseline model on the 64 features.
        """
        if not self.is_loaded or self.model is None:
            self._load_model()

        if not self.is_loaded or self.model is None:
            return {
                "available": False,
                "status": "model_not_loaded",
                "prediction_binary": None,
                "probability": None,
                "feature_count": len(features),
                "model_version": "nova_audio_baseline_v1"
            }

        try:
            df = pd.DataFrame([features])[AUDIO_FEATURE_COLUMNS]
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
                "feature_count": len(AUDIO_FEATURE_COLUMNS),
                "model_version": "nova_audio_baseline_v1"
            }
        except Exception as e:
            logger.error(f"[AUDIO_MODEL] Inference failed: {e}")
            return {
                "available": False,
                "status": f"inference_error: {str(e)}",
                "prediction_binary": None,
                "probability": None,
                "feature_count": len(features),
                "model_version": "nova_audio_baseline_v1"
            }

audio_model_service = AudioModelService()
