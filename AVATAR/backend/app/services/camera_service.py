import sys
import time
import json
import logging
# pyrefly: ignore [missing-import]
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional

from app.config import settings
from app.services.face_model_service import face_model_service
from app.services.gaze_model_service import gaze_model_service

logger = logging.getLogger(__name__)

# Try importing VideoFeatureExtractor from Nova_Face_Model
face_model_dir = settings.FACE_MODEL_DIR
if str(face_model_dir) not in sys.path and face_model_dir.exists():
    sys.path.insert(0, str(face_model_dir))

try:
    from src.videoprocessor import VideoFeatureExtractor
    _extractor_available = True
except Exception as e:
    logger.warning(f"[CAMERA_SERVICE] Could not import VideoFeatureExtractor: {e}")
    VideoFeatureExtractor = None
    _extractor_available = False


class CameraService:
    """
    Manages live webcam frame ingestion, MediaPipe facial landmark extraction,
    AU computation, head-pose/eye-gaze tracking, and individual model inference.
    """
    def __init__(self):
        self.feature_extractor: Optional[Any] = None
        self._init_extractor()

    def _init_extractor(self):
        if not _extractor_available or VideoFeatureExtractor is None:
            return

        task_path = settings.FACE_MODEL_DIR / "models" / "face_landmarker.task"
        if task_path.exists():
            try:
                self.feature_extractor = VideoFeatureExtractor(model_path=task_path)
                logger.info(f"[CAMERA_SERVICE] Initialized VideoFeatureExtractor with {task_path.name}")

                # Enhance to capture normalized 2D facial landmarks for live researcher visualization
                orig_detect = self.feature_extractor.landmarker.detect
                orig_process = self.feature_extractor.process_frame
                detected_pts: list = []

                def wrapped_detect(mp_image):
                    res = orig_detect(mp_image)
                    nonlocal detected_pts
                    if res.face_landmarks and len(res.face_landmarks) > 0:
                        detected_pts = [
                            [round(lm.x, 4), round(lm.y, 4)]
                            for lm in res.face_landmarks[0]
                        ]
                    else:
                        detected_pts = []
                    return res

                def wrapped_process(frame_bgr, timestamp_ms=0):
                    data = orig_process(frame_bgr, timestamp_ms=timestamp_ms)
                    data["keypoints_2d"] = list(detected_pts)
                    return data

                self.feature_extractor.landmarker.detect = wrapped_detect
                self.feature_extractor.process_frame = wrapped_process

            except Exception as e:
                logger.warning(f"[CAMERA_SERVICE] Failed to initialize VideoFeatureExtractor: {e}")
                self.feature_extractor = None
        else:
            logger.warning(f"[CAMERA_SERVICE] face_landmarker.task not found at {task_path}")

    def get_session_camera_dir(self, session_id: str) -> Path:
        cam_dir = settings.SESSIONS_DIR / session_id / "camera"
        cam_dir.mkdir(parents=True, exist_ok=True)
        return cam_dir

    def save_frame(
        self,
        session_id: str,
        frame_bytes: bytes,
        timestamp_ms: int,
        frame_index: int
    ) -> Path:
        """
        Saves a single incoming webcam JPEG frame to the session camera buffer.
        """
        cam_dir = self.get_session_camera_dir(session_id)
        frame_path = cam_dir / f"frame_{frame_index:05d}_{timestamp_ms}.jpg"
        with open(frame_path, "wb") as f:
            f.write(frame_bytes)
        return frame_path

    def process_frame_bytes(self, frame_bytes: bytes, timestamp_ms: int = 0) -> Dict[str, Any]:
        """
        Extracts MediaPipe landmarks and features directly from in-memory JPEG bytes.
        """
        if self.feature_extractor is None:
            self._init_extractor()

        nparr = np.frombuffer(frame_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {
                "timestamp": timestamp_ms,
                "confidence": 0.0,
                "success": 0,
                "error": "Failed to decode JPEG image"
            }

        if self.feature_extractor is not None:
            try:
                data = self.feature_extractor.process_frame(img, timestamp_ms=timestamp_ms)
                return data
            except Exception as e:
                logger.warning(f"[CAMERA_SERVICE] Frame processing exception: {e}")
                return {
                    "timestamp": timestamp_ms,
                    "confidence": 0.0,
                    "success": 0,
                    "error": str(e)
                }
        else:
            return {
                "timestamp": timestamp_ms,
                "confidence": 0.0,
                "success": 0,
                "error": "VideoFeatureExtractor not available"
            }

    def process_session_frames(
        self,
        session_id: str,
        purge_raw_images: bool = False
    ) -> Dict[str, Any]:
        """
        Processes all captured frames for a session:
        1. Reads and extracts temporal features for each frame.
        2. Computes Face features (35) and runs FaceModelService.predict().
        3. Computes Gaze features (16) and runs GazeModelService.predict().
        4. Calculates camera performance statistics (valid ratio, drop rate, errors).
        """
        cam_dir = self.get_session_camera_dir(session_id)
        frame_files = sorted(cam_dir.glob("frame_*.jpg"))

        total_frames = len(frame_files)
        if total_frames == 0:
            logger.info(f"[CAMERA_SERVICE] No camera frames recorded for session {session_id}.")
            return {
                "available": False,
                "status": "no_frames_recorded",
                "total_frames": 0,
                "valid_frames": 0,
                "failed_frames": 0,
                "face_detection_rate": 0.0,
                "face_features": {},
                "face_prediction": {"available": False, "status": "no_frames_recorded"},
                "gaze_features": {},
                "gaze_prediction": {"available": False, "status": "no_frames_recorded"}
            }

        logger.info(f"[CAMERA_SERVICE] Processing {total_frames} camera frames for session {session_id}...")
        frame_records = []

        for idx, fpath in enumerate(frame_files):
            try:
                # Extract timestamp from filename: frame_00001_171234567.jpg
                parts = fpath.stem.split("_")
                ts_ms = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else int(idx * 1000)

                with open(fpath, "rb") as f:
                    fbytes = f.read()

                rec = self.process_frame_bytes(fbytes, timestamp_ms=ts_ms)
                rec["frame"] = idx + 1
                frame_records.append(rec)
            except Exception as e:
                logger.warning(f"[CAMERA_SERVICE] Error reading frame {fpath.name}: {e}")
                frame_records.append({
                    "frame": idx + 1,
                    "timestamp": 0,
                    "confidence": 0.0,
                    "success": 0,
                    "error": str(e)
                })

        df_frames = pd.DataFrame(frame_records)
        
        # Save frame time series to CSV in session directory
        df_frames.to_csv(cam_dir / "frame_timeseries.csv", index=False)

        valid_mask = (df_frames.get("success", 0) == 1) & (df_frames.get("confidence", 0) >= 0.5)
        valid_frames_count = int(valid_mask.sum())
        failed_frames_count = total_frames - valid_frames_count
        face_detection_rate = round(float(valid_frames_count / total_frames), 4) if total_frames > 0 else 0.0

        # 1. Face Features & Model Prediction
        face_feats = face_model_service.extract_features_from_temporal_df(df_frames)
        face_pred = face_model_service.predict(face_feats) if valid_frames_count > 0 else {
            "available": False,
            "status": "insufficient_valid_face_frames",
            "prediction_binary": None,
            "probability": None,
            "feature_count": len(face_feats)
        }

        # 2. Gaze Features & Model Prediction
        if valid_frames_count > 0 and "x_0" in df_frames.columns:
            gaze_x = ((df_frames["x_0"] + df_frames["x_1"]) / 2.0).fillna(0.0).values
            gaze_y = ((df_frames["y_0"] + df_frames["y_1"]) / 2.0).fillna(0.0).values
            conf = df_frames["confidence"].fillna(0.0).values
            hrx = df_frames.get("Rx", pd.Series(0.0, index=df_frames.index)).fillna(0.0).values
            hry = df_frames.get("Ry", pd.Series(0.0, index=df_frames.index)).fillna(0.0).values
            hrz = df_frames.get("Rz", pd.Series(0.0, index=df_frames.index)).fillna(0.0).values

            gaze_feats = gaze_model_service.compute_window_features(
                gaze_x=gaze_x,
                gaze_y=gaze_y,
                confidence=conf,
                head_rx=hrx,
                head_ry=hry,
                head_rz=hrz
            )
            gaze_pred = gaze_model_service.predict(gaze_feats)
        else:
            gaze_feats = {f: 0.0 for f in gaze_model_service.model_path.name if hasattr(gaze_model_service, 'selected_features')} if hasattr(gaze_model_service, 'selected_features') else {}
            gaze_pred = {
                "available": False,
                "status": "insufficient_valid_gaze_samples",
                "prediction_binary": None,
                "probability": None,
                "feature_count": 16
            }

        # Save summary JSON
        summary = {
            "session_id": session_id,
            "total_frames": total_frames,
            "valid_frames": valid_frames_count,
            "failed_frames": failed_frames_count,
            "face_detection_rate": face_detection_rate,
            "face_prediction": face_pred,
            "gaze_prediction": gaze_pred,
            "processed_at": time.time()
        }
        with open(cam_dir / "camera_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)

        # Optional raw JPEG cleanup if configured
        if purge_raw_images:
            for fpath in frame_files:
                try:
                    fpath.unlink()
                except Exception:
                    pass

        return {
            "available": valid_frames_count > 0,
            "status": "success" if valid_frames_count > 0 else "no_valid_face_frames",
            "total_frames": total_frames,
            "valid_frames": valid_frames_count,
            "failed_frames": failed_frames_count,
            "face_detection_rate": face_detection_rate,
            "face_features": face_feats,
            "face_prediction": face_pred,
            "gaze_features": gaze_feats,
            "gaze_prediction": gaze_pred
        }


camera_service = CameraService()
