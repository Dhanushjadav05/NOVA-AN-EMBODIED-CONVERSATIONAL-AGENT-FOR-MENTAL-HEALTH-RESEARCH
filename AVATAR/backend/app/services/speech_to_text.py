import wave
import logging
from pathlib import Path
from app.config import settings

logger = logging.getLogger(__name__)

class SpeechToTextService:
    def __init__(self):
        self.groq_client = None
        self._init_client()

    def _init_client(self):
        if settings.is_groq_configured:
            try:
                from groq import Groq
                self.groq_client = Groq(api_key=settings.GROQ_API_KEY)
                logger.info("[STT] Groq STT client initialized successfully.")
            except Exception as e:
                logger.error(f"[STT] Failed to initialize Groq client: {e}")
                self.groq_client = None
        else:
            logger.info("[STT] GROQ_API_KEY is not configured in backend/.env")

    def validate_wav(self, audio_file_path: Path) -> bool:
        """Validates that the file exists, has a valid RIFF header, and contains audio samples."""
        if not audio_file_path.exists() or audio_file_path.stat().st_size < 44:
            return False
        try:
            with wave.open(str(audio_file_path), 'rb') as w:
                return w.getnchannels() > 0 and w.getframerate() > 0 and w.getnframes() > 0
        except Exception:
            return False

    def _sanitize_error(self, err_msg: str) -> str:
        """Removes any API keys from error messages."""
        if settings.GROQ_API_KEY and settings.GROQ_API_KEY in err_msg:
            err_msg = err_msg.replace(settings.GROQ_API_KEY, "[REDACTED]")
        return err_msg

    async def transcribe(self, audio_file_path: Path) -> str:
        """
        Transcribes a validated user WAV audio file using Groq Whisper STT.
        Raises ValueError for invalid audio or RuntimeError if transcription fails.
        """
        if not audio_file_path.exists() or audio_file_path.stat().st_size == 0:
            raise ValueError("Audio file is empty or does not exist.")

        if not self.validate_wav(audio_file_path):
            raise ValueError("Invalid WAV format: file does not have a valid RIFF header or contains 0 frames.")

        # Re-check client in case .env was updated
        if self.groq_client is None and settings.is_groq_configured:
            self._init_client()

        if not self.groq_client:
            logger.error("[STT] provider=GROQ failed: GROQ_API_KEY is not configured in backend/.env")
            raise RuntimeError("Speech-to-text failed: GROQ_API_KEY is not configured in backend/.env")

        try:
            logger.info(f"[STT] provider=GROQ model={settings.GROQ_STT_MODEL} file={audio_file_path.name}")
            with open(audio_file_path, "rb") as audio_file:
                transcription = self.groq_client.audio.transcriptions.create(
                    model=settings.GROQ_STT_MODEL,
                    file=(audio_file_path.name, audio_file.read(), "audio/wav"),
                    language="en",
                    temperature=0.0
                )
            
            transcript = transcription.text.strip() if hasattr(transcription, "text") else str(transcription).strip()
            if not transcript:
                if settings.PIPELINE_STRICT_MODE:
                    logger.error("[STT] Strict mode failure: Groq STT returned empty transcript.")
                    raise RuntimeError("Speech-to-text failed in strict mode: Groq STT returned an empty transcript.")
                logger.warning("[STT] Groq returned empty transcript for audio turn.")
                transcript = "(silence)"

            logger.info(f"[STT] transcript=\"{transcript}\"")
            return transcript

        except Exception as e:
            raw_err = str(e)
            sanitized_err = self._sanitize_error(raw_err)
            
            # Check specific error types if groq module is available
            try:
                from groq import AuthenticationError, RateLimitError, NotFoundError, APIConnectionError
                if isinstance(e, AuthenticationError):
                    clean_msg = "Groq STT authentication failed: Invalid or expired GROQ_API_KEY."
                elif isinstance(e, RateLimitError):
                    clean_msg = "Groq STT rate limit reached. Please wait a moment and try again."
                elif isinstance(e, NotFoundError):
                    clean_msg = f"Groq STT model '{settings.GROQ_STT_MODEL}' not found or unavailable."
                elif isinstance(e, APIConnectionError):
                    clean_msg = "Groq STT network connection failed. Check your internet connection."
                else:
                    clean_msg = f"Groq STT error: {sanitized_err}"
            except Exception:
                clean_msg = f"Groq STT error: {sanitized_err}"

            logger.error(f"[STT] {clean_msg}")
            raise RuntimeError(f"Speech-to-text failed: {clean_msg}")

stt_service = SpeechToTextService()
