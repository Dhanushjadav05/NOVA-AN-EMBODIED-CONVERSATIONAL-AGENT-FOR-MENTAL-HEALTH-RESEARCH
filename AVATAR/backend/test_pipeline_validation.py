import sys
import os
import wave
import struct
import math
import io
from pathlib import Path
from unittest.mock import AsyncMock, patch
# pyrefly: ignore [missing-import]
from fastapi.testclient import TestClient

backend_dir = Path(r"C:\Users\dhanu\AVATAR\backend")
sys.path.insert(0, str(backend_dir))

from app.main import app
from app.config import settings

def generate_test_wav(duration: float = 1.0, freq: float = 440.0) -> bytes:
    sample_rate = 16000
    num_samples = int(sample_rate * duration)
    stream = io.BytesIO()
    with wave.open(stream, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            t = float(i) / sample_rate
            val = 0.3 * math.sin(2.0 * math.pi * freq * t)
            sample = int(val * 32767.0)
            frames.extend(struct.pack('<h', sample))
        wav_file.writeframes(frames)
    return stream.getvalue()

def test_full_pipeline():
    print("==================================================")
    print("   STARTING END-TO-END PIPELINE VALIDATION TEST")
    print("==================================================")
    client = TestClient(app)

    # 1. Test /health
    print("\n[TEST 1] GET /health")
    res = client.get("/health")
    assert res.status_code == 200, f"Health check failed: {res.text}"
    health_data = res.json()
    print(f"Health Response: {health_data}")
    assert health_data["status"] == "healthy"
    assert "groq" in health_data["providers"]
    assert "elevenlabs" in health_data["providers"]

    # 2. Test /health/providers
    print("\n[TEST 2] GET /health/providers")
    res = client.get("/health/providers")
    assert res.status_code == 200, f"Providers check failed: {res.text}"
    prov_data = res.json()
    print(f"Provider Health Response: {prov_data}")
    assert prov_data["status"] == "ok"
    assert prov_data["groq_stt_model"] == settings.GROQ_STT_MODEL
    assert prov_data["groq_chat_model"] == settings.GROQ_CHAT_MODEL
    assert prov_data["fallback_audio_present"] is True

    # 3. Test /session/start
    print("\n[TEST 3] POST /session/start")
    res = client.post("/session/start", json={"research_id": "PARTICIPANT_TEST_001"})
    assert res.status_code == 200, f"Session start failed: {res.text}"
    session_data = res.json()
    session_id = session_data["session_id"]
    print(f"Session Created: {session_id} (Participant: {session_data['research_id']})")

    # 4. Test /chat/audio turn with mocked STT transcript to test complete downstream flow
    print("\n[TEST 4] POST /chat/audio (Testing full turn execution)")
    test_wav = generate_test_wav(duration=1.5, freq=300.0)
    files = {
        "file": ("user_test.wav", test_wav, "audio/wav")
    }
    data = {
        "session_id": session_id
    }
    
    with patch("app.services.speech_to_text.stt_service.transcribe", new_callable=AsyncMock) as mock_stt:
        mock_stt.return_value = "Hello Nova, how are you today?"
        res = client.post("/chat/audio", data=data, files=files)
        assert res.status_code == 200, f"Chat audio failed: {res.status_code} - {res.text}"
        turn_data = res.json()
        print(f"Turn Response:")
        print(f" - Turn ID: {turn_data['turn_id']}")
        print(f" - Transcript: \"{turn_data['user_transcript']}\"")
        print(f" - Audio Analysis: available={turn_data['audio_analysis']['available']}")
        print(f" - Messages Count: {len(turn_data['messages'])}")
        print(f" - Nova Text: \"{turn_data['response']['text']}\"")
        print(f" - Facial Expression: {turn_data['response']['facial_expression']}")
        print(f" - Animation: {turn_data['response']['animation']}")
        print(f" - Audio URL: {turn_data['response']['audio_url']}")
        print(f" - Processing Time: {turn_data['processing_time_seconds']}s")

    # 5. Test audio download from static endpoint
    audio_url = turn_data['response']['audio_url']
    print(f"\n[TEST 5] GET {audio_url}")
    res = client.get(audio_url)
    assert res.status_code == 200, f"Audio download failed: {res.status_code}"
    audio_bytes = res.content
    print(f"Audio Downloaded: {len(audio_bytes)} bytes")
    
    # Verify WAV RIFF header
    with wave.open(io.BytesIO(audio_bytes), 'rb') as w:
        print(f"WAV Info: Channels={w.getnchannels()}, Rate={w.getframerate()}Hz, Frames={w.getnframes()}, SampWidth={w.getsampwidth()}")
        assert w.getnchannels() > 0
        assert w.getframerate() > 0
        assert w.getnframes() > 0
        assert w.getsampwidth() == 2

    # 6. Test /session/{session_id}/turns
    print(f"\n[TEST 6] GET /session/{session_id}/turns")
    res = client.get(f"/session/{session_id}/turns")
    assert res.status_code == 200, f"Get turns failed: {res.text}"
    turns_data = res.json()
    print(f"Stored Turns in DB: {len(turns_data['turns'])}")
    assert len(turns_data['turns']) >= 1
    stored_turn = turns_data['turns'][0]
    print(f"Stored Turn #1: avatar_text=\"{stored_turn['avatar_text']}\", expression=\"{stored_turn['facial_expression']}\"")

    print("\n==================================================")
    print("  ALL PIPELINE VALIDATION TESTS PASSED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    test_full_pipeline()
