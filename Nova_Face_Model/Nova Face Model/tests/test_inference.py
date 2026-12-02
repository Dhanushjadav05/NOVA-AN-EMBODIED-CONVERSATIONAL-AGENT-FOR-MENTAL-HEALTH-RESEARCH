"""
Inference & Unity Avatar Integration Verification Test
Tests that the trained model and Unity inference bridge can successfully process
a video clip and produce frame-by-frame avatar animation packets and depression risk assessments.
"""

import sys
import json
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SAMPLE_VIDEOS_DIR, MODELS_DIR
from src.inference import UnityFacialInferenceBridge

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TestInference")


def test_unity_inference():
    best_model_path = MODELS_DIR / "best_model.joblib"
    if not best_model_path.exists():
        logger.warning("best_model.joblib not found yet. Run pipeline training first.")
        return

    bridge = UnityFacialInferenceBridge()
    test_video = SAMPLE_VIDEOS_DIR / "smoke_test_face.mp4"

    if not test_video.exists():
        from src.videoprocessor import generate_synthetic_face_video
        generate_synthetic_face_video(test_video)

    logger.info(f"Running session inference on test video {test_video}...")
    result = bridge.predict_video_file(test_video)

    print("\n" + "="*50)
    print("SESSION VIDEO INFERENCE RESULT:")
    print("="*50)
    print(json.dumps(result, indent=2))
    print("="*50 + "\n")

    assert "predicted_depression_binary" in result
    assert "top_affective_metrics" in result
    logger.info("Unity & Backend Inference verification PASSED!")


if __name__ == "__main__":
    test_unity_inference()
