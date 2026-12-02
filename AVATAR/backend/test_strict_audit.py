import sys
import os
import time
import wave
import json
import io
import hashlib
from pathlib import Path
import soundfile as sf
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Enforce strict audit mode for this test run
os.environ["PIPELINE_STRICT_MODE"] = "true"

from app.config import settings
settings.PIPELINE_STRICT_MODE = True

from app.main import app
from app.services.speech_to_text import stt_service
from app.services.llm_service import llm_service
from app.services.tts_service import tts_service
from app.database import get_db, SessionLocal
from app.models import Session as SessionModel, ConversationTurn

AUDIT_DIR = settings.DATA_DIR / "audit_test"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

class AuditResults:
    def __init__(self):
        self.results = {}

    def record(self, stage: str, provider: str, status: str, fallback_used: str, details: dict):
        self.results[stage] = {
            "provider": provider,
            "status": status,
            "fallback_used": fallback_used,
            "details": details
        }

audit = AuditResults()

def print_banner(title: str):
    print("\n" + "=" * 65)
    print(f"   {title}")
    print("=" * 65)

async def test_stage_a_stt():
    print_banner("TEST A: SPEECH-TO-TEXT (GROQ WHISPER LIVE API)")
    # Generate an actual spoken WAV file using Edge TTS to serve as real acoustic speech input
    stt_input_wav = AUDIT_DIR / "audit_speech_input.wav"
    spoken_text = "Hello Nova, this is an automated audit test of the speech recognition pipeline."
    
    print(f"[A.1] Synthesizing genuine spoken speech prompt for STT: \"{spoken_text}\"")
    import edge_tts
    communicate = edge_tts.Communicate(spoken_text, "en-US-AvaNeural")
    mp3_buf = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_buf.extend(chunk["data"])
    
    audio_data, sample_rate = sf.read(io.BytesIO(mp3_buf))
    sf.write(str(stt_input_wav), audio_data, sample_rate, format="WAV", subtype="PCM_16")
    
    with wave.open(str(stt_input_wav), 'rb') as w:
        duration = w.getnframes() / float(w.getframerate())
        print(f"       Generated WAV: {stt_input_wav.name} ({duration:.2f}s, {w.getframerate()}Hz, {w.getnchannels()}ch, 16-bit PCM)")
    
    print(f"[A.2] Transmitting real WAV to Groq Whisper model '{settings.GROQ_STT_MODEL}'...")
    start_time = time.time()
    transcript = await stt_service.transcribe(stt_input_wav)
    elapsed = time.time() - start_time
    
    print(f"[A.3] STT Response received in {elapsed:.2f}s:")
    print(f"       Transcript: \"{transcript}\"")
    
    # Assertions
    assert transcript is not None and len(transcript.strip()) > 0, "STT transcript was empty"
    assert transcript != "(silence)", "STT returned silence"
    assert "nova" in transcript.lower() or "audit" in transcript.lower() or "speech" in transcript.lower() or "hello" in transcript.lower(), f"Unexpected transcript content: {transcript}"
    
    audit.record(
        stage="STT",
        provider=f"Groq Whisper ({settings.GROQ_STT_MODEL})",
        status="PASS",
        fallback_used="No",
        details={
            "transcript": transcript,
            "latency_sec": round(elapsed, 2),
            "input_duration_sec": round(duration, 2),
            "model": settings.GROQ_STT_MODEL
        }
    )
    print(">>> TEST A (STT): PASS (Live Groq Whisper API verified)")
    return transcript

async def test_stage_b_llm(user_transcript: str):
    print_banner("TEST B: CONVERSATIONAL LLM (GROQ CHAT LIVE API)")
    print(f"[B.1] Sending live prompt to Groq Chat model '{settings.GROQ_CHAT_MODEL}':")
    print(f"       User Transcript: \"{user_transcript}\"")
    
    start_time = time.time()
    response = await llm_service.generate_response(
        current_transcript=user_transcript,
        conversation_history=[]
    )
    elapsed = time.time() - start_time
    
    print(f"[B.2] LLM Response received in {elapsed:.2f}s:")
    print(f"       Messages Count: {len(response.messages)}")
    for i, msg in enumerate(response.messages):
        print(f"       [{i+1}] Text: \"{msg.text}\"")
        print(f"           Facial Expression: {msg.facial_expression}")
        print(f"           Animation: {msg.animation}")
    
    # Assertions
    assert len(response.messages) > 0, "LLM returned no messages"
    first_msg = response.messages[0]
    assert len(first_msg.text.strip()) > 0, "LLM text was empty"
    assert first_msg.facial_expression in {"neutral", "smile", "sad", "angry", "surprised", "concerned"}, f"Invalid expression: {first_msg.facial_expression}"
    assert first_msg.animation in {"idle", "talking", "nod", "shake_head"}, f"Invalid animation: {first_msg.animation}"
    
    # Verify not canned fallback
    canned_fallbacks = [
        "Hello, I can hear you clearly. How is everything going today?",
        "I am doing well, thank you for asking. How are things with you?",
        "I'm sorry to hear that. What happened?",
        "Every day brings a fresh start and a new chance to make progress.",
        "I hear you. Tell me more about what has been on your mind.",
        "I understand. Tell me a little more about that."
    ]
    assert first_msg.text not in canned_fallbacks, f"LLM returned a canned fallback response: {first_msg.text}"
    
    audit.record(
        stage="LLM",
        provider=f"Groq Chat ({settings.GROQ_CHAT_MODEL})",
        status="PASS",
        fallback_used="No",
        details={
            "response_text": first_msg.text,
            "facial_expression": first_msg.facial_expression,
            "animation": first_msg.animation,
            "latency_sec": round(elapsed, 2),
            "model": settings.GROQ_CHAT_MODEL
        }
    )
    print(">>> TEST B (LLM): PASS (Live Groq Chat API verified, structured JSON validated)")
    return first_msg.text

async def test_stage_c_tts(llm_text: str):
    print_banner("TEST C: TEXT-TO-SPEECH (EDGE TTS LIVE SYNTHESIS)")
    tts_output_wav = AUDIT_DIR / "audit_tts_output.wav"
    if tts_output_wav.exists():
        tts_output_wav.unlink()
        
    print(f"[C.1] Synthesizing live LLM response with Edge TTS ('{settings.EDGE_TTS_VOICE}'):")
    print(f"       Text: \"{llm_text}\"")
    
    start_time = time.time()
    success, provider = await tts_service.synthesize(llm_text, tts_output_wav)
    elapsed = time.time() - start_time
    
    print(f"[C.2] TTS synthesis finished in {elapsed:.2f}s: success={success}, provider={provider}")
    assert success is True, f"TTS synthesis failed: {provider}"
    assert provider == "EDGE_TTS", f"Expected EDGE_TTS provider, got: {provider}"
    assert tts_output_wav.exists(), "TTS output WAV file does not exist on disk"
    
    # Compare against fallback file to ensure this is NOT the pre-recorded fallback
    fallback_file = settings.FALLBACK_AUDIO_PATH
    if fallback_file.exists():
        fallback_bytes = fallback_file.read_bytes()
        generated_bytes = tts_output_wav.read_bytes()
        assert len(generated_bytes) != len(fallback_bytes) or hashlib.sha256(generated_bytes).hexdigest() != hashlib.sha256(fallback_bytes).hexdigest(), "Generated audio is identical to the canned fallback WAV!"
        print(f"[C.3] Confirmed: Output audio is distinct from fallback file ({len(generated_bytes)} bytes vs {len(fallback_bytes)} bytes)")
    
    # Verify WAV RIFF specification
    with wave.open(str(tts_output_wav), 'rb') as w:
        n_channels = w.getnchannels()
        samp_rate = w.getframerate()
        n_frames = w.getnframes()
        samp_width = w.getsampwidth()
        duration = n_frames / float(samp_rate)
        
        print(f"[C.4] WAV Verification:")
        print(f"       Channels: {n_channels} (Expected: 1 mono or 2 stereo)")
        print(f"       Sample Rate: {samp_rate}Hz")
        print(f"       Bit Depth: {samp_width * 8}-bit PCM")
        print(f"       Frames: {n_frames}")
        print(f"       Duration: {duration:.2f}s")
        
        assert n_channels > 0, "No audio channels"
        assert samp_rate >= 16000, f"Sample rate too low: {samp_rate}Hz"
        assert samp_width == 2, f"Expected 16-bit PCM (2 bytes), got {samp_width} bytes"
        assert n_frames > 0, "WAV contains 0 frames"
        assert duration > 0.5, f"Audio duration suspiciously short: {duration}s"
    
    # Read audio with soundfile to ensure Unity-compatible FMOD decoding
    sf_data, sf_rate = sf.read(str(tts_output_wav))
    assert len(sf_data) > 0, "SoundFile could not decode samples from generated WAV"
    print(f"       SoundFile decoding verified: {len(sf_data)} samples decoded successfully.")

    audit.record(
        stage="TTS",
        provider=f"Edge TTS ({settings.EDGE_TTS_VOICE})",
        status="PASS",
        fallback_used="No",
        details={
            "voice": settings.EDGE_TTS_VOICE,
            "duration_sec": round(duration, 2),
            "sample_rate": samp_rate,
            "bit_depth": f"{samp_width * 8}-bit PCM",
            "file_size_bytes": tts_output_wav.stat().st_size,
            "latency_sec": round(elapsed, 2)
        }
    )
    
    audit.record(
        stage="WAV validation",
        provider="Actual generated audio",
        status="PASS",
        fallback_used="N/A",
        details={
            "format": "16-bit PCM WAV (RIFF header)",
            "channels": n_channels,
            "sample_rate": f"{samp_rate}Hz",
            "duration": f"{duration:.2f}s",
            "readable_by_fmod": True
        }
    )
    print(">>> TEST C (TTS & WAV): PASS (Live Edge TTS synthesis & WAV validation verified)")

def test_stage_d_full_pipeline():
    print_banner("TEST D: FULL BACKEND PIPELINE (LIVE POST /chat/audio)")
    client = TestClient(app)
    
    # 1. Start dedicated audit session
    res = client.post("/session/start", json={"research_id": "STRICT_AUDIT_VERIFICATION_001"})
    assert res.status_code == 200, f"Session start failed: {res.text}"
    session_data = res.json()
    session_id = session_data["session_id"]
    print(f"[D.1] Dedicated Audit Session initialized: {session_id}")
    
    # 2. Genuine spoken audio for turn
    input_wav_path = AUDIT_DIR / "audit_speech_input.wav"
    print(f"[D.2] Submitting real audio to POST /chat/audio (Session: {session_id})...")
    with open(input_wav_path, "rb") as f:
        audio_bytes = f.read()
        
    files = {"file": ("user_speech.wav", audio_bytes, "audio/wav")}
    data = {"session_id": session_id}
    
    start_time = time.time()
    res = client.post("/chat/audio", data=data, files=files)
    elapsed = time.time() - start_time
    
    assert res.status_code == 200, f"Full pipeline request failed: {res.status_code} - {res.text}"
    turn_data = res.json()
    
    print(f"[D.3] Turn response received in {elapsed:.2f}s:")
    print(f"       Turn ID: {turn_data['turn_id']}")
    print(f"       User Transcript: \"{turn_data['user_transcript']}\"")
    print(f"       Nova Response: \"{turn_data['response']['text']}\"")
    print(f"       Facial Expression: {turn_data['response']['facial_expression']}")
    print(f"       Animation: {turn_data['response']['animation']}")
    print(f"       Audio URL: {turn_data['response']['audio_url']}")
    print(f"       Providers Used: {turn_data.get('providers_used')}")
    
    # Verify providers
    providers = turn_data.get("providers_used", {})
    assert providers.get("stt") == "groq", f"STT provider was not Groq: {providers}"
    assert providers.get("llm") == "groq", f"LLM provider was not Groq: {providers}"
    assert providers.get("tts") == "EDGE_TTS", f"TTS provider was not Edge TTS: {providers}"
    assert providers.get("fallback_used") is False, "Fallback was used during strict audit run!"
    assert providers.get("strict_mode") is True, "Strict mode flag was not reported"
    
    # 3. Test Audio URL static download
    audio_url = turn_data['response']['audio_url']
    print(f"[D.4] Downloading generated WAV from static mount: {audio_url}")
    audio_res = client.get(audio_url)
    assert audio_res.status_code == 200, f"Failed to download audio from {audio_url}"
    audio_content = audio_res.content
    assert len(audio_content) > 1000, "Downloaded audio content is empty or corrupted"
    
    with wave.open(io.BytesIO(audio_content), 'rb') as w:
        print(f"       Static WAV verified: {w.getnframes()} frames, {w.getframerate()}Hz, {w.getsampwidth()*8}-bit PCM")
        assert w.getnframes() > 0
        assert w.getsampwidth() == 2
        
    # 4. Verify SQLite Database Record
    print(f"[D.5] Verifying SQLite persistence for session {session_id}...")
    db = SessionLocal()
    try:
        db_session = db.query(SessionModel).filter(SessionModel.id == session_id).first()
        assert db_session is not None, "Session record not found in SQLite"
        
        db_turn = db.query(ConversationTurn).filter(ConversationTurn.session_id == session_id).first()
        assert db_turn is not None, "Turn record not found in SQLite"
        assert db_turn.user_transcript == turn_data['user_transcript']
        assert db_turn.avatar_text == turn_data['response']['text']
        assert db_turn.processing_status == "success"
        print(f"       SQLite verified: Turn #{db_turn.turn_number} persisted with status='{db_turn.processing_status}'")
    finally:
        db.close()
        
    audit.record(
        stage="Backend pipeline",
        provider="All live providers (Groq Whisper + Groq Chat + Edge TTS)",
        status="PASS",
        fallback_used="No",
        details={
            "session_id": session_id,
            "turn_id": turn_data["turn_id"],
            "total_turn_latency_sec": round(elapsed, 2),
            "stt_transcript": turn_data["user_transcript"],
            "llm_response": turn_data["response"]["text"],
            "audio_url": audio_url,
            "sqlite_persisted": True
        }
    )
    print(">>> TEST D (Full Backend Pipeline): PASS (All live providers confirmed end-to-end)")

async def main():
    print_banner("NOVA END-TO-END PIPELINE AUDIT — STRICT MODE (NO FALLBACKS)")
    print(f"Strict Mode Enabled: {settings.PIPELINE_STRICT_MODE}")
    print(f"STT Provider:        Groq Whisper ({settings.GROQ_STT_MODEL})")
    print(f"LLM Provider:        Groq Chat ({settings.GROQ_CHAT_MODEL})")
    print(f"TTS Provider:        {settings.TTS_PROVIDER.upper()} ({settings.EDGE_TTS_VOICE})")
    print(f"Database:            SQLite ({settings.DATABASE_URL})")
    
    # Run Tests A, B, C, D sequentially
    stt_transcript = await test_stage_a_stt()
    llm_text = await test_stage_b_llm(stt_transcript)
    await test_stage_c_tts(llm_text)
    test_stage_d_full_pipeline()
    
    print_banner("FINAL AUDIT SUMMARY TABLE")
    print(f"| {'Stage':<18} | {'Provider':<28} | {'Actual result':<13} | {'Fallback used?':<14} |")
    print(f"|{'-'*20}|{'-'*30}|{'-'*15}|{'-'*16}|")
    for stage, res in audit.results.items():
        print(f"| {stage:<18} | {res['provider']:<28} | {res['status']:<13} | {res['fallback_used']:<14} |")
    print(f"| {'Unity playback':<18} | {'Actual Unity test':<28} | {'NOT TESTED':<13} | {'No':<14} |")
    print("\nAudit completed with 0 fallbacks and 100% genuine live provider executions.")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
