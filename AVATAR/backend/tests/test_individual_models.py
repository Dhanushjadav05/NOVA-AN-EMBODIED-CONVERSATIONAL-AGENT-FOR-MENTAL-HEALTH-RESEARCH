import sys
import numpy as np
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.services.audio_model_service import audio_model_service, AUDIO_FEATURE_COLUMNS
from app.services.face_model_service import face_model_service
from app.services.gaze_model_service import gaze_model_service, GAZE_FEATURE_COLUMNS

def test_audio_model():
    print("=== Testing Audio Model Service ===")
    assert audio_model_service.is_loaded, "Audio model is not loaded"
    
    # Test valid features
    dummy_feats = {col: float(np.random.randn()) for col in AUDIO_FEATURE_COLUMNS}
    res = audio_model_service.predict(dummy_feats)
    print(f"Audio Prediction Result: {res}")
    assert res["available"] is True
    assert res["status"] == "success"
    assert res["prediction_binary"] in (0, 1)
    assert res["probability"] is not None
    assert res["feature_count"] == 64
    
    # Test missing/empty features
    empty_res = audio_model_service.predict({})
    print(f"Audio Empty Feats Result: {empty_res['status']}")

def test_face_model():
    print("\n=== Testing Face Model Service ===")
    assert face_model_service.is_loaded, "Face model is not loaded"
    
    # Test valid features
    dummy_feats = {col: float(abs(np.random.randn())) for col in face_model_service.selected_features}
    res = face_model_service.predict(dummy_feats)
    print(f"Face Prediction Result: {res}")
    assert res["available"] is True
    assert res["status"] == "success"
    assert res["prediction_binary"] in (0, 1)
    assert res["feature_count"] == len(face_model_service.selected_features)

def test_gaze_model():
    print("\n=== Testing Gaze Model Service ===")
    assert gaze_model_service.is_loaded, "Gaze model is not loaded"
    
    # Test valid features
    dummy_feats = {col: float(abs(np.random.randn())) for col in GAZE_FEATURE_COLUMNS}
    res = gaze_model_service.predict(dummy_feats)
    print(f"Gaze Prediction Result: {res}")
    assert res["available"] is True
    assert res["status"] == "success"
    assert res["prediction_binary"] in (0, 1)
    assert res["feature_count"] == 16

if __name__ == "__main__":
    test_audio_model()
    test_face_model()
    test_gaze_model()
    print("\n>>> ALL INDIVIDUAL MODEL TESTS PASSED SUCCESSFULLY! <<<")
