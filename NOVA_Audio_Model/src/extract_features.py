
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
AUDIO_PATH = PROJECT_DIR / "data" / "raw" / "300_AUDIO.wav"
OUTPUT_PATH = (
    PROJECT_DIR / "data" / "features" / "participant_300_features.csv"
)

SAMPLE_RATE = 16000
SEGMENT_SECONDS = 5


def main():
    if not AUDIO_PATH.exists():
        print(f"Audio file not found: {AUDIO_PATH}")
        return

    print("Loading audio...")
    audio, sr = sf.read(AUDIO_PATH, dtype="float32")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != SAMPLE_RATE:
        print(f"Resampling from {sr} Hz to {SAMPLE_RATE} Hz...")
        audio = librosa.resample(
            audio, orig_sr=sr, target_sr=SAMPLE_RATE
        )
        sr = SAMPLE_RATE

    segment_length = SEGMENT_SECONDS * sr
    rows = []

    total_segments = int(np.ceil(len(audio) / segment_length))
    print(f"Extracting features from {total_segments} segments...")

    for i, start in enumerate(range(0, len(audio), segment_length)):
        segment = audio[start:start + segment_length]

        # Ignore extremely short final fragments
        if len(segment) < sr:
            continue

        # Acoustic features
        rms = librosa.feature.rms(y=segment)[0]
        zcr = librosa.feature.zero_crossing_rate(y=segment)[0]
        centroid = librosa.feature.spectral_centroid(
            y=segment, sr=sr
        )[0]
        bandwidth = librosa.feature.spectral_bandwidth(
            y=segment, sr=sr
        )[0]
        rolloff = librosa.feature.spectral_rolloff(
            y=segment, sr=sr
        )[0]

        # Thirteen MFCC coefficients
        mfcc = librosa.feature.mfcc(
            y=segment, sr=sr, n_mfcc=13
        )

        features = {
            "participant_id": 300,
            "segment_index": i,
            "start_seconds": round(start / sr, 2),
            "end_seconds": round(
                (start + len(segment)) / sr, 2
            ),
            "rms_mean": float(np.mean(rms)),
            "zero_crossing_rate_mean": float(np.mean(zcr)),
            "spectral_centroid_mean": float(np.mean(centroid)),
            "spectral_bandwidth_mean": float(np.mean(bandwidth)),
            "spectral_rolloff_mean": float(np.mean(rolloff)),
        }

        for j in range(13):
            features[f"mfcc_{j + 1}_mean"] = float(
                np.mean(mfcc[j])
            )
            features[f"mfcc_{j + 1}_std"] = float(
                np.std(mfcc[j])
            )

        rows.append(features)

        if (i + 1) % 20 == 0:
            print(f"Processed {i + 1}/{total_segments} segments")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)

    print("\nFeature extraction complete!")
    print(f"Segments processed: {len(rows)}")
    print(f"Features per segment: {len(rows[0]) - 4 if rows else 0}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
