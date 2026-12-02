
from pathlib import Path
import soundfile as sf

# Change this path if your audio file is stored elsewhere.
audio_path = Path(
    r"C:\Users\dhanu\OneDrive\Documents\NOVA_Audio_Model\data\raw\300_AUDIO.wav"
)

if not audio_path.exists():
    print("Audio file not found!")
    print("Expected location:", audio_path)
    print("Place 300_AUDIO.wav inside the data/raw folder.")
else:
    info = sf.info(str(audio_path))

    print("\n--- NOVA Audio Inspection ---")
    print("File:", audio_path.name)
    print("Sample rate:", info.samplerate, "Hz")
    print("Channels:", info.channels)
    print("Duration:", round(info.duration, 2), "seconds")
    print("Format:", info.format)
    print("Audio inspection completed!")
