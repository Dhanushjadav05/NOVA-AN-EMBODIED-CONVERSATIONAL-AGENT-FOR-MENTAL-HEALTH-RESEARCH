import sys
import shutil
import sqlite3
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.config import settings

def run_diagnostics():
    print("==================================================")
    print("      AVATAR BACKEND SYSTEM DIAGNOSTICS")
    print("==================================================")

    # 1. Python Environment
    print(f"Python Version:              {sys.version.split()[0]}")
    
    # 2. Key Frameworks & Libraries
    try:
        # pyrefly: ignore [missing-import]
        import fastapi
        print(f"FastAPI:                     Installed ({fastapi.__version__})")
    except ImportError:
        print("FastAPI:                     NOT INSTALLED")

    try:
        # pyrefly: ignore [missing-import]
        import uvicorn
        print(f"Uvicorn:                     Installed ({uvicorn.__version__})")
    except ImportError:
        print("Uvicorn:                     NOT INSTALLED")

    try:
        # pyrefly: ignore [missing-import]
        import pydantic
        print(f"Pydantic:                    Installed ({pydantic.__version__})")
    except ImportError:
        print("Pydantic:                    NOT INSTALLED")

    try:
        import sqlalchemy
        print(f"SQLAlchemy:                  Installed ({sqlalchemy.__version__})")
    except ImportError:
        print("SQLAlchemy:                  NOT INSTALLED")

    try:
        # pyrefly: ignore [missing-import]
        import groq
        print(f"Groq SDK:                    Installed ({groq.__version__})")
    except ImportError:
        print("Groq SDK:                    NOT INSTALLED (Run: pip install groq)")

    try:
        # pyrefly: ignore [missing-import]
        import edge_tts
        print(f"Edge-TTS SDK:                Installed ({edge_tts.__version__})")
    except ImportError:
        print("Edge-TTS SDK:                NOT INSTALLED (Run: pip install edge-tts)")

    try:
        # pyrefly: ignore [missing-import]
        import soundfile
        print(f"SoundFile (WAV Engine):      Installed ({soundfile.__version__})")
    except ImportError:
        print("SoundFile:                   NOT INSTALLED (Run: pip install soundfile)")

    try:
        # pyrefly: ignore [missing-import]
        import elevenlabs
        ver = getattr(elevenlabs, "__version__", "Installed")
        print(f"ElevenLabs SDK:              {ver}")
    except ImportError:
        print("ElevenLabs SDK:              NOT INSTALLED")

    # 3. System Binaries
    ffmpeg_found = shutil.which(settings.FFMPEG_PATH) is not None
    print(f"FFmpeg Binary:               {'FOUND (' + settings.FFMPEG_PATH + ')' if ffmpeg_found else 'NOT FOUND (Optional, SoundFile handles PCM WAV)'}")

    rhubarb_found = shutil.which(settings.RHUBARB_PATH) is not None
    print(f"Rhubarb Binary:              {'FOUND (' + settings.RHUBARB_PATH + ')' if rhubarb_found else 'NOT FOUND (Amplitude fallback active in Unity)'}")

    # 4. Database
    try:
        conn = sqlite3.connect(str(settings.DATA_DIR / "avatar.db"))
        conn.close()
        print(f"SQLite Database:             ACCESSIBLE ({settings.DATA_DIR / 'avatar.db'})")
    except Exception as e:
        print(f"SQLite Database:             ERROR ({e})")

    # 5. Environment & API Configuration
    env_file = backend_dir / ".env"
    print(f".env File Detected:          {'YES (' + str(env_file) + ')' if env_file.exists() else 'NO (Check backend/.env)'}")
    print(f"Groq Key Configured:         {'YES' if settings.is_groq_configured else 'NO (Get key at https://console.groq.com/keys)'}")
    print(f"Groq STT Model:              {settings.GROQ_STT_MODEL} ({'READY' if settings.is_groq_stt_configured else 'NOT CONFIGURED'})")
    print(f"Groq Chat Model:             {settings.GROQ_CHAT_MODEL} ({'READY' if settings.is_groq_chat_configured else 'NOT CONFIGURED'})")
    print(f"Active TTS Provider:         {settings.TTS_PROVIDER.upper()}")
    print(f"Edge TTS Voice:              {settings.EDGE_TTS_VOICE} (Free, No Key Required)")
    print(f"ElevenLabs Key Configured:   {'YES' if settings.is_elevenlabs_configured else 'NO'}")
    print(f"ElevenLabs Voice Configured: {'YES' if settings.is_elevenlabs_voice_configured else 'NO'} ({settings.ELEVENLABS_VOICE_ID})")
    print(f"ElevenLabs Model:            {settings.ELEVENLABS_MODEL_ID}")
    print(f"Fallback Audio Present:      {'YES (' + str(settings.FALLBACK_AUDIO_PATH) + ')' if settings.FALLBACK_AUDIO_PATH.exists() else 'NO'}")
    print(f"Strict Audit Mode:           {'ENABLED (No Fallbacks Allowed)' if settings.PIPELINE_STRICT_MODE else 'DISABLED (Standard Operation)'}")
    print("Future Audio Model:          NOT CONFIGURED (Interface ready)")
    print(f"Backend Server Port:         {settings.BACKEND_PORT}")

    print("==================================================")
    print("Diagnostics completed successfully. No secret values were exposed.")
    print("==================================================")

if __name__ == "__main__":
    run_diagnostics()
