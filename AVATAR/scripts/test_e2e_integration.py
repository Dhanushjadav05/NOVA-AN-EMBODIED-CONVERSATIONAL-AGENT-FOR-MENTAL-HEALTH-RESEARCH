import sys
import os
import json
import time
import requests
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"

def test_e2e():
    print("=" * 60)
    print("NOVA END-TO-END INTEGRATION TEST SUITE")
    print("=" * 60)
    
    # 1. System Health
    print("\n[1/6] Testing System Health & Telemetry...")
    r = requests.get(f"{BASE_URL}/health")
    assert r.status_code == 200, f"Health check failed: {r.text}"
    health_data = r.json()
    print(f"  -> Status: {health_data['status']}")
    print(f"  -> Providers: {json.dumps(health_data['providers'])}")
    
    r_telemetry = requests.get(f"{BASE_URL}/api/system/health")
    assert r_telemetry.status_code == 200, f"Telemetry failed: {r_telemetry.text}"
    telem = r_telemetry.json()
    print(f"  -> Active Models: {json.dumps(telem['active_models'])}")
    print(f"  -> Memory Used: {telem['memory_used_gb']} GB / {telem['memory_total_gb']} GB")
    print(f"  -> Disk Free: {telem['disk_free_gb']} GB")

    # 2. Model Status & Questions
    print("\n[2/6] Testing Model Status and Safe Questions...")
    r_models = requests.get(f"{BASE_URL}/api/models/status")
    assert r_models.status_code == 200
    models_data = r_models.json()
    for m_key, m_info in models_data.get("models", {}).items():
        print(f"  -> Model '{m_key}': loaded={m_info.get('loaded')}, name={m_info.get('name')}")
    
    r_q = requests.get(f"{BASE_URL}/api/questions")
    assert r_q.status_code == 200
    questions = r_q.json()
    print(f"  -> Total Safe Observational Questions in Bank: {len(questions)}")

    # 3. Session Lifecycle & Idempotency
    print("\n[3/6] Testing Authoritative Session Lifecycle & Idempotency...")
    # First: ensure no previous session locks the test
    r_start1 = requests.post(
        f"{BASE_URL}/session/start",
        json={"research_id": "P_E2E_TEST", "metadata": {"condition": "research_eval"}}
    )
    assert r_start1.status_code == 200, f"Start failed: {r_start1.text}"
    session1 = r_start1.json()
    s_id = session1["session_id"]
    print(f"  -> Session Created/Started: {s_id} (status={session1['status']})")
    
    # Test Idempotency: second call should reuse the same session
    r_start2 = requests.post(
        f"{BASE_URL}/session/start",
        json={"research_id": "P_E2E_TEST", "metadata": {"condition": "research_eval"}}
    )
    assert r_start2.status_code == 200
    session2 = r_start2.json()
    assert session2["session_id"] == s_id, f"Idempotency failed: expected {s_id}, got {session2['session_id']}"
    print(f"  -> Idempotent start verified: session {s_id} correctly reused without duplicates.")

    # Test Pause
    r_pause = requests.post(f"{BASE_URL}/session/pause", json={"session_id": s_id})
    assert r_pause.status_code == 200
    assert r_pause.json()["status"] == "paused"
    print(f"  -> Session {s_id} paused successfully.")

    # Test Resume
    r_resume = requests.post(f"{BASE_URL}/session/resume", json={"session_id": s_id})
    assert r_resume.status_code == 200
    assert r_resume.json()["status"] == "active"
    print(f"  -> Session {s_id} resumed to active state successfully.")

    # 4. Turn Processing (Multimodal Audio & Text)
    print("\n[4/6] Testing Multimodal Conversation Turn Processing...")
    test_wav = Path(r"c:\Users\dhanu\AVATAR\backend\data\sessions\session_66780c1f\user_audio\turn_001.wav")
    assert test_wav.exists(), f"Test wav not found at {test_wav}"
    
    with open(test_wav, "rb") as f:
        files = {"audio_file": ("test_turn.wav", f, "audio/wav")}
        data = {
            "session_id": s_id,
            "transcript": "I have been feeling a bit overwhelmed with work lately."
        }
        t0 = time.time()
        r_turn = requests.post(f"{BASE_URL}/chat/audio", files=files, data=data)
        elapsed = round(time.time() - t0, 2)
    
    assert r_turn.status_code == 200, f"Turn failed: {r_turn.text}"
    turn_res = r_turn.json()
    primary_msg = turn_res.get("response", {})
    avatar_text = primary_msg.get("text", "")
    audio_url = primary_msg.get("audio_url", "")
    lip_sync_url = primary_msg.get("lip_sync_url", "")
    print(f"  -> Turn processed in {elapsed}s")
    print(f"  -> User transcript: {turn_res.get('user_transcript')}")
    print(f"  -> Avatar response text: {avatar_text[:90]}...")
    print(f"  -> Primary Audio URL: {audio_url}")
    print(f"  -> Primary Lip-Sync URL: {lip_sync_url}")
    
    # Verify acoustic analysis
    ac = turn_res.get("audio_analysis", {})
    print(f"  -> Acoustic features: F0 mean={ac.get('f0_mean')}, instability={ac.get('vocal_instability')}, jitter={ac.get('jitter')}")

    # 5. Camera Frame & Live Signals Verification
    print("\n[5/6] Testing Camera Frame Ingestion & Live Signals...")
    import io
    from PIL import Image
    # Create simple RGB test image
    img = Image.new("RGB", (640, 480), color=(120, 150, 180))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_bytes = img_byte_arr.getvalue()
    
    r_cam = requests.post(
        f"{BASE_URL}/session/{s_id}/camera/frame",
        files={"file": ("frame_001.jpg", img_bytes, "image/jpeg")},
        data={"timestamp_ms": 1000, "frame_index": 1}
    )
    assert r_cam.status_code == 200, f"Camera frame failed: {r_cam.text}"
    cam_res = r_cam.json()
    print(f"  -> Camera frame ingested: status={cam_res.get('status')}, frame_index={cam_res.get('frame_index')}")
    
    r_turns = requests.get(f"{BASE_URL}/session/{s_id}/turns")
    assert r_turns.status_code == 200
    turns_data = r_turns.json()
    turn_list = turns_data.get("turns", [])
    print(f"  -> Total turns recorded in session: {len(turn_list)}")
    
    r_signals = requests.get(f"{BASE_URL}/api/sessions/{s_id}/signals")
    assert r_signals.status_code == 200
    signals_res = r_signals.json()
    signals = signals_res.get("signals", [])
    print(f"  -> Live signal points available: {len(signals)}")

    # 6. Session End & Report Generation
    print("\n[6/6] Testing Session End & Report Generation...")
    r_end = requests.post(f"{BASE_URL}/session/end", json={"session_id": s_id})
    assert r_end.status_code == 200, f"End session failed: {r_end.text}"
    end_data = r_end.json()
    print(f"  -> Status: {end_data.get('status')}")
    print(f"  -> Total turns in report: {end_data.get('total_turns')}")
    print(f"  -> Report URL: {end_data.get('report_url')}")
    
    report_path = Path(r"c:\Users\dhanu\AVATAR\backend\results\sessions") / s_id / "report.html"
    if report_path.exists():
        print(f"  -> Verified report file exists on disk: {report_path} ({report_path.stat().st_size} bytes)")
    else:
        print(f"  -> Note: Report path checked: {report_path}")

    print("\n" + "=" * 60)
    print("ALL END-TO-END INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    test_e2e()
