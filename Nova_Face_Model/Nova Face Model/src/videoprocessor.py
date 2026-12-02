"""
Video Processing and Real-Time Facial Feature Extraction Engine
Uses MediaPipe FaceLandmarker to extract 478 3D landmarks, 52 ARKit/FACS blendshapes,
head pose (yaw, pitch, roll), gaze vectors, and temporal dynamics from raw video feeds.
Designed for offline batch video analysis and real-time Unity Avatar / Python backend integration.
"""

import math
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from src.config import (
    MEDIAPIPE_MODEL_PATH,
    MEDIAPIPE_TO_FACS,
    SAMPLE_VIDEOS_DIR,
    MIN_FACE_CONFIDENCE
)

logger = logging.getLogger("FacialPipeline.VideoProcessor")


class VideoFeatureExtractor:
    """
    Extracts high-resolution facial expression and behavioral dynamics
    from video streams using MediaPipe FaceLandmarker.
    """
    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = Path(model_path) if model_path else MEDIAPIPE_MODEL_PATH
        if not self.model_path.exists():
            from src.downloader import ensure_mediapipe_model
            self.model_path = ensure_mediapipe_model()

        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        logger.info(f"Initialized MediaPipe FaceLandmarker with model {self.model_path}")

    @staticmethod
    def _matrix_to_euler(matrix: np.ndarray) -> Tuple[float, float, float]:
        """
        Decomposes 4x4 facial transformation matrix into Euler angles
        Rx (Pitch), Ry (Yaw), Rz (Roll) in radians.
        """
        if matrix is None or matrix.shape != (4, 4):
            return 0.0, 0.0, 0.0
        
        R = matrix[:3, :3]
        sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        singular = sy < 1e-6

        if not singular:
            rx = math.atan2(R[2, 1], R[2, 2])
            ry = math.atan2(-R[2, 0], sy)
            rz = math.atan2(R[1, 0], R[0, 0])
        else:
            rx = math.atan2(-R[1, 2], R[1, 1])
            ry = math.atan2(-R[2, 0], sy)
            rz = 0.0
        return rx, ry, rz

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: int = 0) -> Dict[str, float]:
        """
        Process a single image frame and extract standardized facial metrics.
        Returns a dictionary containing Action Units, head pose, gaze, and tracking confidence.
        """
        h, w, _ = frame_bgr.shape
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = self.landmarker.detect(mp_image)

        frame_data: Dict[str, float] = {
            "timestamp": timestamp_ms / 1000.0,
            "confidence": 0.0,
            "success": 0
        }

        # Check if face was detected
        if not result.face_landmarks or len(result.face_landmarks) == 0:
            # Populate default zeros
            for au in MEDIAPIPE_TO_FACS.keys():
                frame_data[au] = 0.0
            for pose in ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]:
                frame_data[pose] = 0.0
            for gaze in ["x_0", "y_0", "z_0", "x_1", "y_1", "z_1"]:
                frame_data[gaze] = 0.0
            frame_data["ear_left"] = 0.0
            frame_data["ear_right"] = 0.0
            frame_data["mar"] = 0.0
            return frame_data

        frame_data["confidence"] = 1.0
        frame_data["success"] = 1

        # Extract blendshapes
        blendshapes_dict = {}
        if result.face_blendshapes and len(result.face_blendshapes) > 0:
            for b in result.face_blendshapes[0]:
                blendshapes_dict[b.category_name] = b.score

        # Map ARKit blendshapes to standardized Action Units (AUs)
        # Note: OpenFace regression AUs scale ~0.0 to 5.0, blendshapes scale 0.0 to 1.0.
        # We multiply by 5.0 for regression AUs to ensure domain compatibility.
        for au_name, shape_names in MEDIAPIPE_TO_FACS.items():
            vals = [blendshapes_dict.get(s, 0.0) for s in shape_names]
            avg_val = float(np.mean(vals)) if vals else 0.0
            if au_name.endswith("_r"):
                frame_data[au_name] = avg_val * 5.0
            else:
                frame_data[au_name] = 1.0 if avg_val > 0.35 else 0.0

        # Extract Head Pose
        if result.facial_transformation_matrixes and len(result.facial_transformation_matrixes) > 0:
            mat = np.array(result.facial_transformation_matrixes[0])
            rx, ry, rz = self._matrix_to_euler(mat)
            frame_data["Rx"] = rx
            frame_data["Ry"] = ry
            frame_data["Rz"] = rz
            frame_data["Tx"] = float(mat[0, 3])
            frame_data["Ty"] = float(mat[1, 3])
            frame_data["Tz"] = float(mat[2, 3])
        else:
            frame_data["Rx"] = 0.0
            frame_data["Ry"] = 0.0
            frame_data["Rz"] = 0.0
            frame_data["Tx"] = 0.0
            frame_data["Ty"] = 0.0
            frame_data["Tz"] = 0.0

        # Gaze estimation from ARKit eye gaze blendshapes
        eye_look_in = blendshapes_dict.get("eyeLookInLeft", 0.0)
        eye_look_out = blendshapes_dict.get("eyeLookOutLeft", 0.0)
        eye_look_up = blendshapes_dict.get("eyeLookUpLeft", 0.0)
        eye_look_down = blendshapes_dict.get("eyeLookDownLeft", 0.0)

        frame_data["x_0"] = eye_look_out - eye_look_in
        frame_data["y_0"] = eye_look_up - eye_look_down
        frame_data["z_0"] = -1.0
        frame_data["x_1"] = frame_data["x_0"]
        frame_data["y_1"] = frame_data["y_0"]
        frame_data["z_1"] = -1.0

        # Landmarks: Eye Aspect Ratio (EAR) & Mouth Aspect Ratio (MAR)
        landmarks = result.face_landmarks[0]
        pts = np.array([[lm.x * w, lm.y * h] for lm in landmarks])

        # Left eye: 362 (outer), 382 (bottom), 381 (bottom), 263 (inner), 386 (top), 385 (top)
        # Right eye: 33 (outer), 160 (top), 158 (top), 133 (inner), 144 (bottom), 153 (bottom)
        try:
            # Left Eye Aspect Ratio
            d_v1 = np.linalg.norm(pts[386] - pts[374])
            d_v2 = np.linalg.norm(pts[385] - pts[380])
            d_h = np.linalg.norm(pts[263] - pts[362])
            frame_data["ear_left"] = float((d_v1 + d_v2) / (2.0 * max(d_h, 1e-4)))

            # Right Eye Aspect Ratio
            d_rv1 = np.linalg.norm(pts[160] - pts[144])
            d_rv2 = np.linalg.norm(pts[158] - pts[153])
            d_rh = np.linalg.norm(pts[33] - pts[133])
            frame_data["ear_right"] = float((d_rv1 + d_rv2) / (2.0 * max(d_rh, 1e-4)))

            # Mouth Aspect Ratio: 13 (upper lip), 14 (lower lip), 78 (left corner), 308 (right corner)
            d_mv = np.linalg.norm(pts[13] - pts[14])
            d_mh = np.linalg.norm(pts[78] - pts[308])
            frame_data["mar"] = float(d_mv / max(d_mh, 1e-4))
        except Exception:
            frame_data["ear_left"] = 0.25
            frame_data["ear_right"] = 0.25
            frame_data["mar"] = 0.10

        return frame_data

    def process_video_file(
        self,
        video_path: Union[str, Path],
        max_frames: Optional[int] = None,
        frame_stride: int = 1
    ) -> pd.DataFrame:
        """
        Process a video file frame-by-frame and return extracted feature time series.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found at {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video stream for {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Processing video: {video_path.name} ({total_frames} frames @ {fps:.1f} FPS)")

        rows = []
        frame_idx = 0
        processed_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_stride == 0:
                timestamp_ms = int((frame_idx / fps) * 1000.0)
                data = self.process_frame(frame, timestamp_ms=timestamp_ms)
                data["frame"] = frame_idx + 1
                rows.append(data)
                processed_count += 1

                if max_frames and processed_count >= max_frames:
                    break

            frame_idx += 1

        cap.release()
        df = pd.DataFrame(rows)
        logger.info(f"Extracted {len(df)} frames from {video_path.name} (Valid face ratio: {(df['success'] == 1).mean():.1%})")
        return df


def generate_synthetic_face_video(
    output_path: Optional[Union[str, Path]] = None,
    duration_sec: float = 3.0,
    fps: int = 30
) -> Path:
    """
    Generates a realistic synthetic test video featuring dynamic facial movements
    (smiling, brow raising, blinking, head turning) to serve as a smoke test asset.
    """
    if output_path is None:
        output_path = SAMPLE_VIDEOS_DIR / "smoke_test_face.mp4"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 640, 480
    total_frames = int(duration_sec * fps)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    center_x, center_y = width // 2, height // 2

    for i in range(total_frames):
        t = i / float(fps)
        img = np.ones((height, width, 3), dtype=np.uint8) * 230

        # Gentle head movement (yaw and pitch)
        head_shift_x = int(math.sin(t * 2.0 * math.pi * 0.5) * 15)
        head_shift_y = int(math.cos(t * 2.0 * math.pi * 0.5) * 10)
        cx = center_x + head_shift_x
        cy = center_y + head_shift_y

        # Draw Face Oval
        cv2.ellipse(img, (cx, cy), (110, 150), 0, 0, 360, (200, 180, 160), -1)
        cv2.ellipse(img, (cx, cy), (110, 150), 0, 0, 360, (150, 120, 100), 2)

        # Eyebrows (Raising and Lowering)
        brow_lift = int(math.sin(t * 2.0 * math.pi * 1.0) * 8)
        left_brow_y = cy - 65 - brow_lift
        right_brow_y = cy - 65 - brow_lift
        cv2.line(img, (cx - 65, left_brow_y), (cx - 20, left_brow_y + 4), (40, 30, 20), 4)
        cv2.line(img, (cx + 20, right_brow_y + 4), (cx + 65, right_brow_y), (40, 30, 20), 4)

        # Eyes & Blinking (periodic blink)
        blink = math.sin(t * 2.0 * math.pi * 1.5) > 0.85
        eye_h = 2 if blink else 10
        cv2.ellipse(img, (cx - 45, cy - 35), (14, eye_h), 0, 0, 360, (250, 250, 250), -1)
        cv2.ellipse(img, (cx + 45, cy - 35), (14, eye_h), 0, 0, 360, (250, 250, 250), -1)
        if not blink:
            cv2.circle(img, (cx - 45, cy - 35), 6, (30, 80, 120), -1)
            cv2.circle(img, (cx + 45, cy - 35), 6, (30, 80, 120), -1)

        # Nose
        cv2.line(img, (cx, cy - 20), (cx - 6, cy + 15), (160, 130, 110), 2)
        cv2.line(img, (cx - 6, cy + 15), (cx + 6, cy + 15), (160, 130, 110), 2)

        # Mouth (Smiling and Opening)
        smile_amp = (math.sin(t * 2.0 * math.pi * 0.8) + 1.0) * 0.5  # 0 to 1
        mouth_w = int(35 + smile_amp * 15)
        mouth_h = int(8 + smile_amp * 12)
        cv2.ellipse(img, (cx, cy + 60), (mouth_w, mouth_h), 0, 0, 180, (60, 50, 180), -1)
        cv2.ellipse(img, (cx, cy + 60), (mouth_w, mouth_h), 0, 0, 180, (40, 30, 120), 2)

        out.write(img)

    out.release()
    logger.info(f"Generated synthetic face smoke-test video at {output_path} ({total_frames} frames)")
    return output_path
