"""
Raw Facial Behavior Data Extractor and Synchronizer
Parses frame-level OpenFace CLNF files (Action Units, Head Pose, Eye Gaze)
for DAIC-WOZ participant sessions with data validation, confidence filtering,
and temporal alignment.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import numpy as np

from src.config import (
    RAW_DIR,
    ACTION_UNITS,
    POSE_FEATURES,
    GAZE_FEATURES,
    MIN_FACE_CONFIDENCE,
    MIN_SUCCESS_FLAG
)

logger = logging.getLogger("FacialPipeline.Extractor")


class ParticipantDataExtractor:
    """
    Loads, cleans, and merges OpenFace CLNF behavior logs for a given participant.
    """
    def __init__(self, raw_dir: Optional[Union[str, Path]] = None):
        self.raw_dir = Path(raw_dir) if raw_dir else RAW_DIR

    def get_participant_path(self, participant_id: int) -> Path:
        return self.raw_dir / f"{participant_id}_P"

    def has_participant_data(self, participant_id: int) -> bool:
        part_path = self.get_participant_path(participant_id)
        if not part_path.exists():
            return False
        has_aus = any((part_path / f"{participant_id}_CLNF_AUs.{ext}").exists() for ext in ["txt", "csv"])
        has_pose = any((part_path / f"{participant_id}_CLNF_pose.{ext}").exists() for ext in ["txt", "csv"])
        return has_aus and has_pose

    def extract_participant_frames(
        self,
        participant_id: int,
        confidence_threshold: float = MIN_FACE_CONFIDENCE,
        filter_success: bool = True
    ) -> Optional[pd.DataFrame]:
        """
        Extract frame-level facial Action Units, Head Pose, and Eye Gaze
        for a participant, synchronizing across modalities and filtering low-confidence frames.
        """
        part_dir = self.get_participant_path(participant_id)
        if not part_dir.exists():
            logger.warning(f"Participant folder {part_dir} does not exist.")
            return None

        # 1. Load Action Units
        aus_path = None
        for ext in ["txt", "csv"]:
            p = part_dir / f"{participant_id}_CLNF_AUs.{ext}"
            if p.exists():
                aus_path = p
                break

        if not aus_path:
            logger.warning(f"Missing Action Units file for participant {participant_id}")
            return None

        try:
            df_aus = pd.read_csv(aus_path, sep=r",\s*", engine="python")
            df_aus.columns = [c.strip() for c in df_aus.columns]
        except Exception as e:
            logger.error(f"Error reading AU file {aus_path}: {e}")
            return None

        # 2. Load Head Pose
        pose_path = None
        for ext in ["txt", "csv"]:
            p = part_dir / f"{participant_id}_CLNF_pose.{ext}"
            if p.exists():
                pose_path = p
                break

        df_pose = None
        if pose_path:
            try:
                df_pose = pd.read_csv(pose_path, sep=r",\s*", engine="python")
                df_pose.columns = [c.strip() for c in df_pose.columns]
            except Exception as e:
                logger.warning(f"Error reading Pose file {pose_path}: {e}")

        # 3. Load Eye Gaze
        gaze_path = None
        for ext in ["txt", "csv"]:
            p = part_dir / f"{participant_id}_CLNF_gaze.{ext}"
            if p.exists():
                gaze_path = p
                break

        df_gaze = None
        if gaze_path:
            try:
                df_gaze = pd.read_csv(gaze_path, sep=r",\s*", engine="python")
                df_gaze.columns = [c.strip() for c in df_gaze.columns]
            except Exception as e:
                logger.warning(f"Error reading Gaze file {gaze_path}: {e}")

        # Merge modalities on 'frame' and 'timestamp'
        merged = df_aus.copy()

        if df_pose is not None:
            pose_cols = [c for c in df_pose.columns if c in POSE_FEATURES or c == "frame"]
            merged = pd.merge(merged, df_pose[pose_cols], on="frame", how="left")

        if df_gaze is not None:
            gaze_cols = [c for c in df_gaze.columns if c in GAZE_FEATURES or c == "frame"]
            merged = pd.merge(merged, df_gaze[gaze_cols], on="frame", how="left")

        total_frames = len(merged)
        if total_frames == 0:
            logger.warning(f"Participant {participant_id} has 0 frames.")
            return None

        # Filter invalid / untracked frames
        valid_mask = pd.Series(True, index=merged.index)
        if "confidence" in merged.columns and confidence_threshold > 0:
            valid_mask = valid_mask & (merged["confidence"] >= confidence_threshold)
        if "success" in merged.columns and filter_success:
            valid_mask = valid_mask & (merged["success"] == MIN_SUCCESS_FLAG)

        valid_frames = valid_mask.sum()
        valid_ratio = valid_frames / total_frames

        if valid_frames == 0:
            logger.warning(f"Participant {participant_id}: All frames filtered out (0/{total_frames} valid).")
            return None

        merged["is_valid_face"] = valid_mask.astype(int)
        merged["participant_id"] = participant_id

        # Replace any infs or nans in numeric columns with forward fill or median
        numeric_cols = merged.select_dtypes(include=[np.number]).columns
        merged[numeric_cols] = merged[numeric_cols].replace([np.inf, -np.inf], np.nan)
        merged[numeric_cols] = merged[numeric_cols].ffill().bfill()

        logger.debug(
            f"Participant {participant_id}: Loaded {total_frames} frames, "
            f"{valid_frames} valid ({valid_ratio:.1%})."
        )
        return merged
