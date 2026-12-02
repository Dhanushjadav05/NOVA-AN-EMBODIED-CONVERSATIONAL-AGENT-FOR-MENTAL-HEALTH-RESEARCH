"""
Facial Behavior Feature Engineering and Temporal Aggregation
Computes clinically validated affective computing markers of depression:
- Smile attenuation and Duchenne smile frequency (AU12 + AU06)
- Sadness/frowning expression frequency and intensity (AU15)
- Sustained brow furrowing (AU04)
- Facial flat affect and emotional expressivity variance
- Head pose dynamics (downward head tilt, psychomotor stillness)
- Gaze aversion and downward gaze direction
- Blink frequency dynamics (AU45)
- Multi-scale temporal statistics and velocities
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    ACTION_UNITS,
    POSE_FEATURES,
    GAZE_FEATURES,
    FEATURES_DIR
)

logger = logging.getLogger("FacialPipeline.FeatureEngineering")


def compute_participant_features(df_frames: pd.DataFrame) -> Dict[str, float]:
    """
    Transforms synchronized frame-level facial behavior time series
    into a participant-level feature representation vector.
    """
    feats: Dict[str, float] = {}

    if "is_valid_face" in df_frames.columns:
        valid_frames = df_frames[df_frames["is_valid_face"] == 1]
    elif "success" in df_frames.columns:
        valid_frames = df_frames[df_frames["success"] == 1]
    else:
        valid_frames = df_frames

    total_frames = len(df_frames)
    n_valid = len(valid_frames)
    feats["total_frames"] = float(total_frames)
    feats["valid_frames"] = float(n_valid)
    feats["valid_frame_ratio"] = float(n_valid / max(total_frames, 1))

    if n_valid < 10:
        logger.warning(f"Participant has fewer than 10 valid frames ({n_valid}).")
        # Return empty dictionary or zeros
        return feats

    # Compute duration in seconds
    if "timestamp" in valid_frames.columns:
        duration_sec = valid_frames["timestamp"].iloc[-1] - valid_frames["timestamp"].iloc[0]
        feats["duration_sec"] = float(max(duration_sec, 1.0))
    else:
        feats["duration_sec"] = float(n_valid / 30.0)

    # 1. Action Units (AUs) - Statistical and Expressivity Metrics
    regression_aus = [c for c in valid_frames.columns if c.startswith("AU") and c.endswith("_r")]
    au_std_list = []

    for au in regression_aus:
        vals = valid_frames[au].values
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        p90_v = float(np.percentile(vals, 90))
        max_v = float(np.max(vals))
        active_ratio = float((vals > 1.0).mean())

        feats[f"{au}_mean"] = mean_v
        feats[f"{au}_std"] = std_v
        feats[f"{au}_p90"] = p90_v
        feats[f"{au}_max"] = max_v
        feats[f"{au}_active_ratio"] = active_ratio

        # First difference / velocity
        diffs = np.diff(vals)
        feats[f"{au}_vel_std"] = float(np.std(diffs))
        au_std_list.append(std_v)

    # Facial Flat Affect Index (Sum of standard deviations across all AUs)
    feats["flat_affect_total_variance"] = float(np.sum(au_std_list))
    feats["flat_affect_mean_variance"] = float(np.mean(au_std_list)) if au_std_list else 0.0

    # 2. Targeted Affective Markers
    # Smile / Positive Affect (AU12 - Lip Corner Puller)
    if "AU12_r" in valid_frames.columns:
        au12 = valid_frames["AU12_r"].values
        feats["smile_ratio"] = float((au12 > 1.0).mean())
        feats["smile_intensity_mean"] = float(np.mean(au12))
        feats["smile_intensity_peak"] = float(np.percentile(au12, 95))
    else:
        feats["smile_ratio"] = 0.0
        feats["smile_intensity_mean"] = 0.0
        feats["smile_intensity_peak"] = 0.0

    # Duchenne Smile Co-occurrence (AU12 + AU06 Cheek Raiser)
    if "AU12_r" in valid_frames.columns and "AU06_r" in valid_frames.columns:
        duchenne_mask = (valid_frames["AU12_r"] > 1.0) & (valid_frames["AU06_r"] > 1.0)
        feats["duchenne_smile_ratio"] = float(duchenne_mask.mean())
    else:
        feats["duchenne_smile_ratio"] = 0.0

    # Frowning / Sadness (AU15 - Lip Corner Depressor)
    if "AU15_r" in valid_frames.columns:
        au15 = valid_frames["AU15_r"].values
        feats["frown_ratio"] = float((au15 > 0.5).mean())
        feats["frown_intensity_mean"] = float(np.mean(au15))
    else:
        feats["frown_ratio"] = 0.0
        feats["frown_intensity_mean"] = 0.0

    # Brow Furrowing / Distress (AU04 - Brow Lowerer)
    if "AU04_r" in valid_frames.columns:
        au04 = valid_frames["AU04_r"].values
        feats["brow_furrow_ratio"] = float((au04 > 1.0).mean())
        feats["brow_furrow_mean"] = float(np.mean(au04))
    else:
        feats["brow_furrow_ratio"] = 0.0
        feats["brow_furrow_mean"] = 0.0

    # Negative-to-Positive Affect Balance
    feats["frown_to_smile_ratio"] = float(
        feats["frown_intensity_mean"] / (feats["smile_intensity_mean"] + 1e-4)
    )

    # Blinking Dynamics (AU45_c or ear blinks)
    if "AU45_c" in valid_frames.columns:
        blinks = valid_frames["AU45_c"].values
        feats["blink_ratio"] = float((blinks == 1).mean())
        # Blink count: rising edges (0 -> 1 transitions)
        blink_transitions = np.sum((blinks[:-1] == 0) & (blinks[1:] == 1))
        duration_min = max(feats["duration_sec"] / 60.0, 0.1)
        feats["blink_rate_per_min"] = float(blink_transitions / duration_min)
    else:
        feats["blink_ratio"] = 0.0
        feats["blink_rate_per_min"] = 0.0

    # 3. Head Pose Dynamics (Pitch, Yaw, Roll, Translations)
    for p in ["Rx", "Ry", "Rz", "Tx", "Ty", "Tz"]:
        if p in valid_frames.columns:
            vals = valid_frames[p].values
            feats[f"{p}_mean"] = float(np.mean(vals))
            feats[f"{p}_std"] = float(np.std(vals))
            diffs = np.diff(vals)
            feats[f"{p}_vel_std"] = float(np.std(diffs))

    # Downward Head Tilt (Negative pitch in radians)
    if "Rx" in valid_frames.columns:
        pitch = valid_frames["Rx"].values
        feats["head_downward_tilt_ratio"] = float((pitch < -0.08).mean())

    # Psychomotor Stillness: head angular velocity magnitude
    if all(k in valid_frames.columns for k in ["Rx", "Ry", "Rz"]):
        d_rx = np.diff(valid_frames["Rx"].values)
        d_ry = np.diff(valid_frames["Ry"].values)
        d_rz = np.diff(valid_frames["Rz"].values)
        ang_speed = np.sqrt(d_rx**2 + d_ry**2 + d_rz**2)
        feats["head_speed_mean"] = float(np.mean(ang_speed))
        feats["head_speed_std"] = float(np.std(ang_speed))
        # Head stillness ratio (angular velocity < 0.02 rad/frame)
        feats["head_stillness_ratio"] = float((ang_speed < 0.02).mean())
    else:
        feats["head_speed_mean"] = 0.0
        feats["head_speed_std"] = 0.0
        feats["head_stillness_ratio"] = 0.0

    # 4. Eye Gaze Dynamics (Downcast Gaze & Direct Gaze Avoidance)
    gaze_y_col = None
    for cand in ["y_h0", "y_0"]:
        if cand in valid_frames.columns:
            gaze_y_col = cand
            break

    if gaze_y_col:
        gy = valid_frames[gaze_y_col].values
        feats["gaze_y_mean"] = float(np.mean(gy))
        feats["gaze_y_std"] = float(np.std(gy))
        # Downward gaze ratio
        feats["downward_gaze_ratio"] = float((gy > 0.15).mean())
    else:
        feats["gaze_y_mean"] = 0.0
        feats["gaze_y_std"] = 0.0
        feats["downward_gaze_ratio"] = 0.0

    # Gaze aversion (deviation from center 0, 0)
    gaze_x_col = None
    for cand in ["x_h0", "x_0"]:
        if cand in valid_frames.columns:
            gaze_x_col = cand
            break

    if gaze_x_col and gaze_y_col:
        gx = valid_frames[gaze_x_col].values
        gy = valid_frames[gaze_y_col].values
        gaze_dist = np.sqrt(gx**2 + gy**2)
        feats["gaze_eccentricity_mean"] = float(np.mean(gaze_dist))
        feats["gaze_aversion_ratio"] = float((gaze_dist > 0.25).mean())
    else:
        feats["gaze_eccentricity_mean"] = 0.0
        feats["gaze_aversion_ratio"] = 0.0

    # Clean any accidental NaNs/Infs
    for k, v in list(feats.items()):
        if np.isnan(v) or np.isinf(v):
            feats[k] = 0.0

    return feats


def generate_feature_metadata(feature_names: List[str]) -> Dict[str, Dict[str, str]]:
    """
    Generates structured scientific metadata for each engineered facial feature.
    """
    metadata: Dict[str, Dict[str, str]] = {}

    for feat in feature_names:
        category = "General"
        description = "Engineered facial behavioral feature"
        hypothesis = "General affective indicator"

        if "smile" in feat or "AU12" in feat:
            category = "Positive Affect / Smiling"
            description = "Lip corner puller (AU12) intensity, duration, and peak."
            hypothesis = "Reduced in clinical depression (attenuated positive affect and anhedonia)."
        elif "duchenne" in feat:
            category = "Positive Affect / Genuine Smile"
            description = "Co-activation of AU12 (lip puller) and AU06 (cheek raiser)."
            hypothesis = "Significantly diminished genuine emotional displays in depressed participants."
        elif "frown" in feat or "AU15" in feat:
            category = "Negative Affect / Sadness"
            description = "Lip corner depressor (AU15) intensity and frequency."
            hypothesis = "Elevated frequency and persistence in depressive states."
        elif "furrow" in feat or "AU04" in feat:
            category = "Distress / Brow Lowering"
            description = "Corrugator supercilii activation (AU04) furrowing the brow."
            hypothesis = "Increased in sustained emotional distress, mental effort, and agitation."
        elif "flat_affect" in feat or "expressivity" in feat:
            category = "Flat Affect / Expressivity"
            description = "Global variance across facial Action Units over the session."
            hypothesis = "Reduced in psychomotor retardation and depressive blunting."
        elif "pitch" in feat or "tilt" in feat:
            category = "Head Pose / Posture"
            description = "Head pitch rotation angle and downward tilting frequency."
            hypothesis = "Depressed individuals display greater downward head orientation."
        elif "head_stillness" in feat or "head_speed" in feat:
            category = "Psychomotor Dynamics"
            description = "Head angular movement velocity and periods of total stillness."
            hypothesis = "Elevated stillness and lower kinematic velocity reflect psychomotor retardation."
        elif "gaze" in feat:
            category = "Eye Gaze Dynamics"
            description = "Downward gaze and eye contact aversion from the camera/avatar."
            hypothesis = "Frequent downward gaze and averted eye contact strongly correlate with depression."
        elif "blink" in feat or "AU45" in feat:
            category = "Oculomotor Dynamics"
            description = "Blink rate per minute and total blink time proportion."
            hypothesis = "Altered dopamine regulation and cognitive load modulate spontaneous blink rates."
        elif feat.startswith("AU"):
            category = "Facial Action Unit"
            description = f"Facial Action Coding System metric for {feat}."
            hypothesis = "Facial muscle movement biomarker."
        elif any(p in feat for p in ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]):
            category = "Head Kinematics"
            description = f"Kinematic head trajectory metric for {feat}."
            hypothesis = "Spatial orientation indicator."

        metadata[feat] = {
            "category": category,
            "description": description,
            "clinical_hypothesis": hypothesis
        }

    # Save to disk
    meta_path = FEATURES_DIR / "feature_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved feature metadata catalog to {meta_path} ({len(metadata)} features documented)")

    return metadata
