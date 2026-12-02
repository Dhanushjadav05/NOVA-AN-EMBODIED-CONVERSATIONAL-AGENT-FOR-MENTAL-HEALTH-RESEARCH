import io
import wave
# pyrefly: ignore [missing-import]
from fastapi.testclient import TestClient

from app.main import app
from app.config import settings

client = TestClient(app)


def generate_synthetic_wav(duration_seconds: float = 1.5, sample_rate: int = 16000) -> bytes:
    """Generates synthetic 16kHz mono WAV bytes for test audio upload."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        # 440 Hz tone
        import math
        num_samples = int(duration_seconds * sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            val = int(32767.0 * 0.3 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            frames.extend(val.to_bytes(2, byteorder="little", signed=True))
        wf.writeframes(frames)
    buffer.seek(0)
    return buffer.read()


def test_full_session_lifecycle_and_report_generation():
    """End-to-end integration test simulating an entire research session and HTML report generation."""
    # 1. Health check
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"

    # 2. Start Session
    start_resp = client.post("/session/start", json={"research_id": "TEST_PARTICIPANT_999"})
    assert start_resp.status_code == 200
    start_data = start_resp.json()
    session_id = start_data["session_id"]
    assert session_id.startswith("session_")
    assert start_data["research_id"] == "TEST_PARTICIPANT_999"

    # 3. Simulate Turn 1 (Audio Turn)
    wav_bytes = generate_synthetic_wav(duration_seconds=1.2)
    turn1_resp = client.post(
        "/chat/audio",
        data={"session_id": session_id},
        files={"file": ("speech_turn1.wav", wav_bytes, "audio/wav")}
    )
    assert turn1_resp.status_code == 200
    turn1_data = turn1_resp.json()
    assert turn1_data["turn_number"] == 1
    assert "response" in turn1_data
    assert turn1_data["response"]["audio_url"] is not None

    # 4. Simulate Turn 2 (Audio Turn)
    turn2_resp = client.post(
        "/chat/audio",
        data={"session_id": session_id},
        files={"file": ("speech_turn2.wav", wav_bytes, "audio/wav")}
    )
    assert turn2_resp.status_code == 200
    turn2_data = turn2_resp.json()
    assert turn2_data["turn_number"] == 2

    # 5. Check Session Turns
    turns_resp = client.get(f"/session/{session_id}/turns")
    assert turns_resp.status_code == 200
    turns_data = turns_resp.json()
    assert len(turns_data["turns"]) == 2

    # 6. Finalize Session (POST /session/end)
    end_resp = client.post(
        "/session/end",
        json={"session_id": session_id, "metadata": {"study_phase": "acceptance_test"}}
    )
    assert end_resp.status_code == 200
    end_data = end_resp.json()
    assert end_data["session_id"] == session_id
    assert end_data["total_turns"] == 2
    assert "report.html" in end_data["report_url"]

    # 7. Check saved artifacts in results/sessions/{session_id}/
    session_res_dir = settings.SESSION_RESULTS_DIR / session_id
    assert session_res_dir.exists(), f"Session result directory not found: {session_res_dir}"

    session_json_path = session_res_dir / "session.json"
    turns_json_path = session_res_dir / "turns.json"
    fusion_json_path = session_res_dir / "fusion_results.json"
    rl_json_path = session_res_dir / "rl_history.json"
    proc_json_path = session_res_dir / "processing_log.json"
    report_html_path = session_res_dir / "report.html"

    assert session_json_path.exists()
    assert turns_json_path.exists()
    assert fusion_json_path.exists()
    assert rl_json_path.exists()
    assert proc_json_path.exists()
    assert report_html_path.exists()

    # 8. Check report HTML content
    html_content = report_html_path.read_text(encoding="utf-8")
    assert session_id in html_content
    assert "NOVA Research Session Report" in html_content
    assert "Multimodal Fusion Transformer" in html_content
    assert "Reinforcement Learning Adaptive Question Selection" in html_content
    assert "Audio Modality" in html_content
    assert "Face Modality" in html_content
    assert "Gaze Modality" in html_content

    # 9. Verify Report Endpoint
    rep_resp = client.get(f"/session/{session_id}/report")
    assert rep_resp.status_code == 200
    rep_data = rep_resp.json()
    assert rep_data["session_id"] == session_id
    assert rep_data["report_url"] == f"/results/sessions/{session_id}/report.html"

    # 10. Verify Static Report Serving
    static_resp = client.get(f"/results/sessions/{session_id}/report.html")
    assert static_resp.status_code == 200
    assert "NOVA Research Session Report" in static_resp.text
    print("\n[SUCCESS] End-to-end session lifecycle and report generation verified.")


if __name__ == "__main__":
    test_full_session_lifecycle_and_report_generation()
