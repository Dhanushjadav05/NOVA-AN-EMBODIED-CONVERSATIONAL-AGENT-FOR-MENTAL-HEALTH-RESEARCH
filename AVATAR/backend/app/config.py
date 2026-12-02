import os
import logging
from pathlib import Path
# pyrefly: ignore [missing-import]
from pydantic_settings import BaseSettings, SettingsConfigDict
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv

logger = logging.getLogger("avatar_config")

# Base Directory: AVATAR/backend/
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env if present
env_path = BASE_DIR / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    # App Settings
    APP_NAME: str = "AVATAR Conversational Agent API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    # Server Binding
    HOST: str = os.getenv("HOST", "0.0.0.0")
    BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", os.getenv("PORT", "8000")))

    # Database & Storage
    DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'avatar.db'}")
    DATA_DIR: Path = BASE_DIR / "data"
    SESSIONS_DIR: Path = BASE_DIR / "data" / "sessions"
    FALLBACK_DIR: Path = BASE_DIR / "data" / "fallback"
    FALLBACK_AUDIO_PATH: Path = BASE_DIR / "data" / "fallback" / "nova_fallback.wav"

    # Groq STT & Conversational LLM (Free-tier friendly)
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_CHAT_MODEL: str = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")
    GROQ_STT_MODEL: str = os.getenv("GROQ_STT_MODEL", "whisper-large-v3")

    # Text-to-Speech Provider ("edge-tts" or "elevenlabs")
    TTS_PROVIDER: str = os.getenv("TTS_PROVIDER", "edge-tts")
    EDGE_TTS_VOICE: str = os.getenv("EDGE_TTS_VOICE", "en-US-AvaNeural")

    # Strict Audit Mode (Disables all fallbacks and canned responses)
    PIPELINE_STRICT_MODE: bool = os.getenv("PIPELINE_STRICT_MODE", "false").lower() in ("true", "1", "yes")

    # ElevenLabs TTS (Optional Secondary Provider)
    ELEVENLABS_API_KEY: str = os.getenv("ELEVENLABS_API_KEY", "")
    ELEVENLABS_VOICE_ID: str = os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")
    ELEVENLABS_MODEL_ID: str = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")

    # Multimodal Behavioral Model Paths
    AUDIO_MODEL_DIR: Path = Path(os.getenv("AUDIO_MODEL_DIR", r"C:\Users\dhanu\OneDrive\Documents\NOVA_Audio_Model"))
    FACE_MODEL_DIR: Path = Path(os.getenv("FACE_MODEL_DIR", r"C:\Users\dhanu\OneDrive\Documents\Nova_Face_Model\Nova Face Model"))
    GAZE_MODEL_DIR: Path = Path(os.getenv("GAZE_MODEL_DIR", r"C:\Users\dhanu\OneDrive\Documents\NOVA_Gaze_Model"))

    # Results & Reporting Directory
    RESULTS_DIR: Path = BASE_DIR / "results"
    SESSION_RESULTS_DIR: Path = BASE_DIR / "results" / "sessions"

    # Rhubarb / FFmpeg settings
    RHUBARB_PATH: str = os.getenv("RHUBARB_PATH", "rhubarb")
    FFMPEG_PATH: str = os.getenv("FFMPEG_PATH", "ffmpeg")

    @property
    def is_groq_configured(self) -> bool:
        return bool(self.GROQ_API_KEY and self.GROQ_API_KEY.strip())

    @property
    def is_groq_stt_configured(self) -> bool:
        return bool(self.is_groq_configured and self.GROQ_STT_MODEL)

    @property
    def is_groq_chat_configured(self) -> bool:
        return bool(self.is_groq_configured and self.GROQ_CHAT_MODEL)

    @property
    def is_edge_tts_configured(self) -> bool:
        return bool(self.EDGE_TTS_VOICE and self.EDGE_TTS_VOICE.strip())

    @property
    def is_elevenlabs_configured(self) -> bool:
        return bool(self.ELEVENLABS_API_KEY and self.ELEVENLABS_API_KEY.strip())

    @property
    def is_elevenlabs_voice_configured(self) -> bool:
        return bool(self.ELEVENLABS_VOICE_ID and self.ELEVENLABS_VOICE_ID.strip())

    def print_safe_summary(self):
        """Prints a safe configuration summary without exposing API keys."""
        summary = (
            "\n==================================================\n"
            "   AVATAR BACKEND - CONFIGURATION SUMMARY\n"
            "==================================================\n"
            f"Groq API Key Configured:     {'YES' if self.is_groq_configured else 'NO (Get key at https://console.groq.com/keys)'}\n"
            f"Groq STT Model:              {self.GROQ_STT_MODEL} ({'READY' if self.is_groq_stt_configured else 'NOT CONFIGURED'})\n"
            f"Groq Chat Model:             {self.GROQ_CHAT_MODEL} ({'READY' if self.is_groq_chat_configured else 'NOT CONFIGURED'})\n"
            f"Active TTS Provider:         {self.TTS_PROVIDER.upper()}\n"
            f"Edge TTS Voice:              {self.EDGE_TTS_VOICE} (Free, No Key Required)\n"
            f"ElevenLabs Configured:       {'YES' if self.is_elevenlabs_configured else 'NO (Optional)'}\n"
            f"Fallback Audio:              {'EXISTS' if self.FALLBACK_AUDIO_PATH.exists() else 'MISSING'}\n"
            f"Strict Audit Mode:           {'ENABLED (No Fallbacks Allowed)' if self.PIPELINE_STRICT_MODE else 'DISABLED (Standard Operation)'}\n"
            f"Audio Model Path:            {self.AUDIO_MODEL_DIR}\n"
            f"Face Model Path:             {self.FACE_MODEL_DIR}\n"
            f"Gaze Model Path:             {self.GAZE_MODEL_DIR}\n"
            f"Database:                    SQLite ({self.DATABASE_URL})\n"
            f"Server Port:                 {self.BACKEND_PORT}\n"
            "=================================================="
        )
        print(summary)
        logger.info("Safe configuration summary printed.")

settings = Settings()

# Ensure directories exist
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
settings.FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
settings.SESSION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
