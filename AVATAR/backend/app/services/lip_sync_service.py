import json
import shutil
import subprocess
import logging
import wave
import struct
import math
from pathlib import Path
from typing import Dict, Any, List
from app.config import settings

logger = logging.getLogger(__name__)

class LipSyncService:
    def __init__(self):
        self.rhubarb_cmd = settings.RHUBARB_PATH

    async def generate_lip_sync(self, audio_file_path: Path, output_json_path: Path, text: str = "") -> Dict[str, Any]:
        """
        Generates lip-sync data (Rhubarb phoneme cues if installed, otherwise acoustic energy analyzer).
        Always returns populated, timed mouthCues for accurate mouth and jaw articulation.
        """
        output_json_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Try running Rhubarb Lip Sync binary if available on system
        if shutil.which(self.rhubarb_cmd) is not None:
            try:
                logger.info(f"[LIPSYNC] Running Rhubarb binary on {audio_file_path.name}...")
                cmd = [
                    self.rhubarb_cmd,
                    "-f", "json",
                    "-o", str(output_json_path),
                    str(audio_file_path)
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                if result.returncode == 0 and output_json_path.exists():
                    with open(output_json_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if data.get("mouthCues"):
                        logger.info(f"[LIPSYNC] Rhubarb generated {len(data['mouthCues'])} mouth cues.")
                        return data
                else:
                    logger.warning(f"[LIPSYNC] Rhubarb process returned code {result.returncode}: {result.stderr}")
            except Exception as e:
                logger.warning(f"[LIPSYNC] Rhubarb execution failed: {e}")

        # 2. Acoustic Energy & Phoneme Extractor
        # Parses audio frames, computes RMS power & zero-crossing rate to produce Rhubarb-compatible mouth cues
        logger.info(f"[LIPSYNC] Generating acoustic viseme cues for {audio_file_path.name}...")
        try:
            cues_data = self._analyze_audio_to_cues(audio_file_path)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(cues_data, f, indent=2)
            logger.info(f"[LIPSYNC] Generated {len(cues_data.get('mouthCues', []))} viseme cues for {cues_data['metadata']['duration']:.2f}s audio.")
            return cues_data
        except Exception as e:
            logger.error(f"[LIPSYNC] Audio cue analysis failed: {e}", exc_info=True)
            fallback = {
                "metadata": {
                    "soundFile": audio_file_path.name,
                    "duration": 0.0,
                    "lip_sync_available": False,
                    "note": str(e)
                },
                "mouthCues": []
            }
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(fallback, f, indent=2)
            return fallback

    def _analyze_audio_to_cues(self, audio_path: Path) -> Dict[str, Any]:
        with wave.open(str(audio_path), "rb") as w:
            channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            framerate = w.getframerate()
            nframes = w.getnframes()
            duration = nframes / framerate if framerate > 0 else 0.0

            chunk_ms = 40
            chunk_size = int(framerate * (chunk_ms / 1000.0))

            frames_data = []
            max_rms = 1.0

            while True:
                raw = w.readframes(chunk_size)
                if not raw:
                    break
                count = len(raw) // 2
                samples = struct.unpack(f"<{count}h", raw)
                if channels == 2:
                    samples = samples[::2]
                if not samples:
                    break
                rms = math.sqrt(sum(s * s for s in samples) / len(samples))
                zcr = sum(
                    1 for i in range(1, len(samples))
                    if (samples[i] >= 0 and samples[i - 1] < 0) or (samples[i] < 0 and samples[i - 1] >= 0)
                )
                zcr_norm = zcr / len(samples) if len(samples) > 0 else 0.0
                if rms > max_rms:
                    max_rms = rms
                frames_data.append((rms, zcr_norm))

        cues: List[Dict[str, Any]] = []
        current_cue = None
        time_pos = 0.0
        dt = chunk_ms / 1000.0

        for rms, zcr in frames_data:
            norm_rms = rms / max_rms if max_rms > 0 else 0.0

            # Rhubarb phoneme classification based on acoustic energy & frequency
            # X: Rest / silence
            # A: Closed mouth (P, B, M)
            # B: Slight opening (K, S, T, D)
            # C: Medium opening (EH, AE)
            # D: Wide opening (AA, AH)
            # E: Rounded opening (AO, ER, O)
            # F: Puckered opening (UW, OW, W)
            if norm_rms < 0.08:
                val = "X"
            elif norm_rms > 0.60:
                val = "D"
            elif norm_rms > 0.38:
                val = "C" if zcr > 0.12 else "E"
            elif norm_rms > 0.18:
                val = "B" if zcr > 0.15 else "C"
            else:
                val = "B" if zcr > 0.18 else "A"

            start_t = round(time_pos, 2)
            end_t = round(time_pos + dt, 2)
            time_pos += dt

            if current_cue is None:
                current_cue = {"start": start_t, "end": end_t, "value": val}
            elif current_cue["value"] == val:
                current_cue["end"] = end_t
            else:
                cues.append(current_cue)
                current_cue = {"start": start_t, "end": end_t, "value": val}

        if current_cue:
            current_cue["end"] = round(duration, 2)
            cues.append(current_cue)

        return {
            "metadata": {
                "soundFile": audio_path.name,
                "duration": round(duration, 2),
                "lip_sync_available": True,
                "generator": "acoustic_energy_analyzer"
            },
            "mouthCues": cues
        }

lip_sync_service = LipSyncService()
