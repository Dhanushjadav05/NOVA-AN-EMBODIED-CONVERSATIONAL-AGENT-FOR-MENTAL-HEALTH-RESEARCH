import io
import sys
import wave
import json
import math
# pyrefly: ignore [missing-import]
import cv2
# pyrefly: ignore [missing-import]
import numpy as np
from pathlib import Path
# pyrefly: ignore [missing-import]
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.main import app
from app.config import settings
from app.services.camera_service import camera_service

client = TestClient(app)


def generate_synthetic_face_jpeg(draw_face: bool = True) -> bytes:
    """Generates an in-memory JPEG frame, either containing a synthetic face or a blank image."""
    img = np.ones((480, 640, 3), dtype=np.uint8) * 220
    if draw_face:
        cx, cy = 320, 240
        # Face oval
        cv2.ellipse(img, (cx, cy), (110, 150), 0, 0, 360, (200, 180, 160), -1)
        # Eyebrows
        cv2.line(img, (cx - 65, cy - 65), (cx - 20, cy - 60), (40, 30, 20), 4)
        cv2.line(img, (cx + 20, cy - 60), (cx + 65, cy - 65), (40, 30, 20), 4)
        # Eyes
        cv2.ellipse(img, (cx - 45, cy - 35), (14, 8), 0, 0, 360, (250, 250, 250), -1)
        cv2.ellipse(img, (cx + 45, cy - 35), (14, 8), 0, 0, 360, (250, 250, 250), -1)
        cv2.circle(img, (cx - 45, cy - 35), 5, (30, 80, 120), -1)
        cv2.circle(img, (cx + 45, cy - 35), 5, (30, 80, 120), -1)
        # Nose
        cv2.line(img, (cx, cy - 20), (cx - 5, cy + 15), (160, 130, 110), 2)
        cv2.line(img, (cx - 5, cy + 15), (cx + 5, cy + 15), (160, 130, 110), 2)
        # Smiling mouth
        cv2.ellipse(img, (cx, cy + 60), (45, 15), 0, 0, 180, (60, 50, 180), -1)

    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


def generate_synthetic_wav(duration_seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        num_samples = int(duration_seconds * sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            val = int(32767.0 * 0.3 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            frames.extend(val.to_bytes(2, byteorder="little", signed=True))
        wf.writeframes(frames)
    buffer.seek(0)
    return buffer.read()


def test_camera_frame_upload_and_buffering():
    """Tests the camera frame upload endpoint and file persistence."""
    start_resp = client.post("/session/start", json={"research_id": "TEST_CAMERA_PARTICIPANT"})
    assert start_resp.status_code == 200
    session_id = start_resp.json()["session_id"]

    # Upload 3 synthetic face frames
    for i in range(3):
        jpg_bytes = generate_synthetic_face_jpeg(draw_face=True)
        res = client.post(
            f"/session/{session_id}/camera/frame",
            data={"timestamp_ms": (i + 1) * 1000, "frame_index": i + 1},
            files={"file": (f"frame_{i+1}.jpg", jpg_bytes, "image/jpeg")}
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "received"
        assert data["frame_index"] == i + 1

    # Check camera status
    stat_res = client.get(f"/session/{session_id}/camera/status")
    assert stat_res.status_code == 200
    stat_data = stat_res.json()
    assert stat_data["buffered_frames"] == 3


def test_camera_service_frame_processing():
    """Tests processing of real/synthetic face frames and extraction of Face and Gaze features."""
    session_id = f"test_cam_proc_{np.random.randint(1000, 9999)}"
    
    # Save 2 frames
    for i in range(2):
        jpg = generate_synthetic_face_jpeg(draw_face=True)
        camera_service.save_frame(session_id, jpg, timestamp_ms=(i + 1) * 1000, frame_index=i + 1)

    result = camera_service.process_session_frames(session_id)
    assert result["total_frames"] == 2
    assert "face_prediction" in result
    assert "gaze_prediction" in result
    assert "face_features" in result
    assert "gaze_features" in result


def test_missing_face_handling():
    """Tests that blank frames without faces are properly detected and flagged."""
    session_id = f"test_no_face_{np.random.randint(1000, 9999)}"
    blank_jpg = generate_synthetic_face_jpeg(draw_face=False)
    
    camera_service.save_frame(session_id, blank_jpg, timestamp_ms=1000, frame_index=1)
    result = camera_service.process_session_frames(session_id)
    
    assert result["total_frames"] == 1
    assert result["valid_frames"] == 0
    assert result["face_detection_rate"] == 0.0


def test_multimodal_end_to_end_session_with_fusion_and_report():
    """Simulates a complete multimodal research session with audio, camera frames, 3-modality fusion, and HTML report."""
    # 1. Start Session
    start_resp = client.post("/session/start", json={"research_id": "PARTICIPANT_LIVE_MULTIMODAL"})
    assert start_resp.status_code == 200
    session_id = start_resp.json()["session_id"]

    # 2. Upload Camera Frames during session
    for i in range(3):
        jpg = generate_synthetic_face_jpeg(draw_face=True)
        res = client.post(
            f"/session/{session_id}/camera/frame",
            data={"timestamp_ms": i * 1000, "frame_index": i + 1},
            files={"file": (f"frame_{i+1}.jpg", jpg, "image/jpeg")}
        )
        assert res.status_code == 200

    # 3. Process 1 Audio Dialogue Turn
    wav_bytes = generate_synthetic_wav(duration_seconds=1.2)
    turn_resp = client.post(
        "/chat/audio",
        data={"session_id": session_id},
        files={"file": ("speech_turn1.wav", wav_bytes, "audio/wav")}
    )
    assert turn_resp.status_code == 200
    turn_data = turn_resp.json()
    assert turn_data["turn_number"] == 1

    # 4. Finalize Session (POST /session/end)
    end_resp = client.post(
        "/session/end",
        json={"session_id": session_id, "metadata": {"test_phase": "multimodal_acceptance"}}
    )
    assert end_resp.status_code == 200
    end_data = end_resp.json()
    assert end_data["session_id"] == session_id
    assert end_data["total_turns"] == 1

    # 5. Verify Generated Artifacts
    session_res_dir = settings.SESSION_RESULTS_DIR / session_id
    assert (session_res_dir / "session.json").exists()
    assert (session_res_dir / "turns.json").exists()
    assert (session_res_dir / "fusion_results.json").exists()
    assert (session_res_dir / "report.html").exists()

    # 6. Verify Fusion Result Content
    with open(session_res_dir / "fusion_results.json", "r") as f:
        fusion_json = json.load(f)
    assert fusion_json["available"] is True
    assert "audio" in fusion_json["modalities_used"]
    assert "missing_modality_mask" in fusion_json
    assert "received_dimensions" in fusion_json
    assert "probabilities" in fusion_json

    # 7. Verify HTML Report Content
    html_report = (session_res_dir / "report.html").read_text(encoding="utf-8")
    assert session_id in html_report
    assert "Multimodal Fusion Transformer" in html_report
    assert "Audio Modality (64 Feats)" in html_report
    assert "Face Modality (35 Feats)" in html_report
    assert "Gaze Modality (16 Feats)" in html_report
    assert "Reinforcement Learning Adaptive Question Selection" in html_report


if __name__ == "__main__":
    test_camera_frame_upload_and_buffering()
    test_camera_service_frame_processing()
    test_missing_face_handling()
    test_multimodal_end_to_end_session_with_fusion_and_report()
    print("\n>>> ALL CAMERA & MULTIMODAL INTEGRATION TESTS PASSED! <<<")
