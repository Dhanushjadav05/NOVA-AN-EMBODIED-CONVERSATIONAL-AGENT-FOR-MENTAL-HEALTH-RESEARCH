"""
Smoke Test Verification Suite
Validates that video processing, MediaPipe FaceLandmarker, feature engineering,
and participant data extraction work end-to-end on test assets before full dataset runs.
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SAMPLE_VIDEOS_DIR
from src.videoprocessor import VideoFeatureExtractor, generate_synthetic_face_video
from src.feature_engineering import compute_participant_features
from src.extractor import ParticipantDataExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("SmokeTest")


def run_video_smoke_test() -> bool:
    """
    Validates MediaPipe video feature extraction on a dynamic synthetic video.
    """
    logger.info("Starting Video Feature Extraction Smoke Test...")
    video_path = SAMPLE_VIDEOS_DIR / "smoke_test_face.mp4"

    # Step 1: Generate or verify synthetic video
    generate_synthetic_face_video(video_path, duration_sec=2.0, fps=30)
    assert video_path.exists(), f"Synthetic video could not be created at {video_path}"

    # Step 2: Initialize extractor and process
    extractor = VideoFeatureExtractor()
    df_frames = extractor.process_video_file(video_path, frame_stride=2)

    assert not df_frames.empty, "Smoke test video extraction yielded an empty DataFrame."
    assert "success" in df_frames.columns, "Missing 'success' tracking flag."
    assert "AU12_r" in df_frames.columns, "Missing 'AU12_r' (smile) feature column."
    assert "Rx" in df_frames.columns, "Missing 'Rx' (head pitch) feature column."

    logger.info(f"Successfully processed {len(df_frames)} frames from smoke test video.")

    # Step 3: Test feature engineering aggregation
    feats = compute_participant_features(df_frames)
    assert len(feats) > 20, f"Expected >20 engineered features, got {len(feats)}"
    assert feats.get("valid_frames", 0) > 0, "No valid frames found during aggregation."

    logger.info(f"Feature engineering smoke test passed: computed {len(feats)} features.")
    return True


def run_participant_smoke_test() -> bool:
    """
    Validates OpenFace CLNF participant data extraction if any raw participant exists.
    """
    logger.info("Starting Participant Data Extractor Smoke Test...")
    extractor = ParticipantDataExtractor()

    # Find first available participant
    raw_dirs = [d for d in extractor.raw_dir.iterdir() if d.is_dir() and d.name.endswith("_P")]
    if not raw_dirs:
        logger.info("No participant folders available yet in data/raw. Skipping participant test.")
        return True

    sample_pid = int(raw_dirs[0].name.split("_")[0])
    logger.info(f"Testing extraction on participant {sample_pid}...")
    df_p = extractor.extract_participant_frames(sample_pid)

    assert df_p is not None and not df_p.empty, f"Participant {sample_pid} extraction failed."
    assert "AU12_r" in df_p.columns, "Missing AU12_r in participant extraction."

    feats = compute_participant_features(df_p)
    assert len(feats) > 50, f"Expected >50 features for participant, got {len(feats)}"

    logger.info(f"Participant smoke test passed for P_{sample_pid} ({len(feats)} features).")
    return True


if __name__ == "__main__":
    try:
        v_ok = run_video_smoke_test()
        p_ok = run_participant_smoke_test()
        if v_ok and p_ok:
            print("\n ALL SMOKE TESTS PASSED SUCCESSFULLY! \n")
            sys.exit(0)
    except Exception as e:
        logger.error(f"SMOKE TEST FAILED: {e}", exc_info=True)
        sys.exit(1)
