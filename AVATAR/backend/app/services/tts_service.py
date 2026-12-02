import io
import wave
import shutil
import logging
# pyrefly: ignore [missing-import]
import httpx
# pyrefly: ignore [missing-import]
import soundfile as sf
from pathlib import Path
from typing import Tuple

from app.config import settings

logger = logging.getLogger(__name__)

class TTSService:
    def __init__(self):
        pass

    def _verify_wav(self, file_path: Path) -> bool:
        """
        Verifies that the file exists and is a structurally valid 16-bit PCM WAV file.
        """
        if not file_path.exists() or file_path.stat().st_size < 44:
            return False
        try:
            with wave.open(str(file_path), 'rb') as w:
                return (
                    w.getnchannels() > 0 and
                    w.getframerate() > 0 and
                    w.getnframes() > 0 and
                    w.getsampwidth() == 2
                )
        except Exception as e:
            logger.error(f"[AUDIO] WAV verification failed for {file_path}: {e}")
            return False

    async def _synthesize_edge_tts(self, text: str, output_path: Path) -> Tuple[bool, str]:
        """
        Synthesizes text to 16-bit PCM WAV using Microsoft Edge TTS (free, no API key required).
        """
        try:
            # pyrefly: ignore [missing-import]
            import edge_tts
            voice = settings.EDGE_TTS_VOICE or "en-US-AvaNeural"
            logger.info(f"[TTS] provider=EDGE_TTS voice={voice}")

            communicate = edge_tts.Communicate(text, voice)
            mp3_stream = bytearray()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3_stream.extend(chunk["data"])

            if len(mp3_stream) == 0:
                logger.error("[TTS] Edge TTS produced empty audio stream.")
                return False, "EDGE_TTS_EMPTY"

            # Decode MP3 stream to PCM samples using soundfile
            audio_data, sample_rate = sf.read(io.BytesIO(mp3_stream))

            # Write standard 16-bit PCM WAV
            sf.write(str(output_path), audio_data, sample_rate, format="WAV", subtype="PCM_16")

            if self._verify_wav(output_path):
                logger.info(f"[TTS] Edge TTS audio generated: {output_path.name} ({output_path.stat().st_size} bytes, {sample_rate}Hz)")
                logger.info("TTS provider: EDGE_TTS (Free neural synthesis succeeded)")
                return True, "EDGE_TTS"
            else:
                logger.warning("[TTS] Generated Edge TTS file failed WAV verification.")
                return False, "EDGE_TTS_INVALID_WAV"

        except Exception as e:
            logger.error(f"[TTS] Edge TTS synthesis exception: {e}")
            return False, "EDGE_TTS_ERROR"

    async def _synthesize_elevenlabs(self, text: str, output_path: Path) -> Tuple[bool, str]:
        """
        Synthesizes text to 16-bit PCM WAV using ElevenLabs API.
        """
        api_key = settings.ELEVENLABS_API_KEY
        voice_id = settings.ELEVENLABS_VOICE_ID
        model_id = settings.ELEVENLABS_MODEL_ID or "eleven_multilingual_v2"

        if model_id in ["eleven_monolingual_v1", "eleven_multilingual_v1"]:
            model_id = "eleven_multilingual_v2"

        if not api_key or not voice_id:
            logger.info("[TTS] ElevenLabs API key or Voice ID not configured.")
            return False, "ELEVENLABS_NOT_CONFIGURED"

        try:
            logger.info(f"[TTS] provider=ELEVENLABS voice_id={voice_id} model={model_id}")
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_24000"
            headers = {
                "Accept": "audio/pcm",
                "Content-Type": "application/json",
                "xi-api-key": api_key
            }
            payload = {
                "text": text,
                "model_id": model_id,
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75
                }
            }

            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code == 200 and len(resp.content) > 0:
                    raw_pcm = resp.content
                    sample_rate = 24000
                    with wave.open(str(output_path), 'wb') as wav_file:
                        wav_file.setnchannels(1)  # Mono
                        wav_file.setsampwidth(2)  # 16-bit PCM
                        wav_file.setframerate(sample_rate)
                        wav_file.writeframes(raw_pcm)

                    if self._verify_wav(output_path):
                        logger.info(f"[TTS] ElevenLabs audio generated ({output_path.stat().st_size} bytes)")
                        logger.info("TTS provider: ELEVENLABS (Live synthesis succeeded)")
                        return True, "ELEVENLABS"
                    else:
                        logger.warning("[TTS] Generated ElevenLabs PCM failed WAV validation.")
                        return False, "ELEVENLABS_INVALID_WAV"
                else:
                    err_text = resp.text
                    if api_key in err_text:
                        err_text = err_text.replace(api_key, "[REDACTED]")
                    logger.warning(f"[TTS] ElevenLabs API returned {resp.status_code}: {err_text}")
                    return False, f"ELEVENLABS_{resp.status_code}"
        except Exception as e:
            err_msg = str(e)
            if api_key and api_key in err_msg:
                err_msg = err_msg.replace(api_key, "[REDACTED]")
            logger.error(f"[TTS] ElevenLabs synthesis exception: {err_msg}")
            return False, "ELEVENLABS_ERROR"

    def _synthesize_sapi(self, text: str, output_path: Path) -> Tuple[bool, str]:
        """
        Synthesizes text into standard 16-bit PCM WAV using Windows SAPI (Microsoft Zira / Hazel / David).
        High-performance, 100% offline, guaranteed spoken voice output on Windows.
        """
        try:
            import win32com.client
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            voices = voice.GetVoices()
            for i in range(voices.Count):
                desc = voices.Item(i).GetDescription()
                if "Zira" in desc or "female" in desc.lower() or "Hazel" in desc:
                    voice.Voice = voices.Item(i)
                    break

            stream = win32com.client.Dispatch("SAPI.SpFileStream")
            stream.Open(str(output_path), 3, False)
            voice.AudioOutputStream = stream
            voice.Speak(text)
            stream.Close()

            if self._verify_wav(output_path):
                logger.info(f"[TTS] SAPI speech generated: {output_path.name} ({output_path.stat().st_size} bytes)")
                logger.info("TTS provider: SAPI (Windows neural/desktop speech synthesis succeeded)")
                return True, "SAPI"
            return False, "SAPI_INVALID_WAV"
        except Exception as e:
            logger.error(f"[TTS] SAPI synthesis exception: {e}")
            return False, "SAPI_ERROR"

    async def synthesize(self, text: str, output_path: Path) -> Tuple[bool, str]:
        """
        Synthesizes text into a standard 16-bit PCM WAV audio file.
        Returns (success: bool, provider_used: str).
        
        Selection Order:
        1. If settings.TTS_PROVIDER == 'edge-tts' -> Edge TTS
        2. If settings.TTS_PROVIDER == 'elevenlabs' -> ElevenLabs TTS
        3. Windows Native SAPI (Microsoft Zira - speaks genuine response words offline)
        4. Local verified WAV fallback
        5. Failed
        """
        if output_path.suffix.lower() != ".wav":
            output_path = output_path.with_suffix(".wav")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        preferred_provider = (settings.TTS_PROVIDER or "sapi").lower().strip()

        # 0. Native Windows SAPI Voice (Speaks genuine response words offline in ~100ms)
        if preferred_provider in ("sapi", "windows", "zira", "local"):
            logger.info(f"[TTS] provider=SAPI (Windows Desktop Speech - Microsoft Zira)")
            sapi_success, sapi_tag = self._synthesize_sapi(text, output_path)
            if sapi_success:
                return True, "SAPI"
            logger.warning("[TTS] SAPI synthesis failed, falling back to other providers...")

        # Strict Mode Execution: No provider switching, no local fallback audio
        if settings.PIPELINE_STRICT_MODE:
            logger.info(f"[TTS] Strict mode active: Synthesizing strictly with {preferred_provider.upper()} (no fallbacks allowed)...")
            if preferred_provider == "elevenlabs":
                success, provider_tag = await self._synthesize_elevenlabs(text, output_path)
                if success:
                    return True, "ELEVENLABS"
                else:
                    logger.error(f"[TTS] Strict mode error: ElevenLabs synthesis failed with {provider_tag}.")
                    return False, "FAILED"
            else:
                success, provider_tag = await self._synthesize_edge_tts(text, output_path)
                if success:
                    return True, "EDGE_TTS"
                else:
                    logger.error(f"[TTS] Strict mode error: Edge TTS synthesis failed with {provider_tag}.")
                    return False, "FAILED"

        # Standard Execution (Fallback allowed)
        if preferred_provider == "elevenlabs":
            success, provider_tag = await self._synthesize_elevenlabs(text, output_path)
            if success:
                return True, "ELEVENLABS"
            
            logger.warning("[TTS] ElevenLabs synthesis failed. Falling back to SAPI...")
            sapi_success, sapi_tag = self._synthesize_sapi(text, output_path)
            if sapi_success:
                return True, "SAPI"
        else:
            # Try SAPI first if Windows, or Edge TTS
            sapi_success, sapi_tag = self._synthesize_sapi(text, output_path)
            if sapi_success:
                return True, "SAPI"

            logger.info("[TTS] SAPI not available, attempting Edge TTS...")
            success, provider_tag = await self._synthesize_edge_tts(text, output_path)
            if success:
                return True, "EDGE_TTS"

            # If Edge TTS fails for any reason, try ElevenLabs if configured
            if settings.is_elevenlabs_configured:
                logger.warning("[TTS] Edge TTS failed. Attempting ElevenLabs...")
                success, provider_tag = await self._synthesize_elevenlabs(text, output_path)
                if success:
                    return True, "ELEVENLABS"

        # Local Fallback Audio (Only when NOT in strict mode)
        fallback_file = settings.FALLBACK_AUDIO_PATH
        if fallback_file.exists() and self._verify_wav(fallback_file):
            logger.warning(f"[TTS] Live TTS unavailable. Using valid local fallback audio from {fallback_file}...")
            shutil.copyfile(str(fallback_file), str(output_path))
            if self._verify_wav(output_path):
                logger.info(f"[AUDIO] WAV validated: {output_path.name}")
                logger.info("TTS provider: LOCAL_FALLBACK (canned audio sample)")
                return True, "LOCAL_FALLBACK"

        logger.error("[TTS] Failed: No TTS provider available and local fallback audio missing.")
        logger.info("TTS provider: FAILED")
        return False, "FAILED"

tts_service = TTSService()
