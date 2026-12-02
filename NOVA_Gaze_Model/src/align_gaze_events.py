
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "OneDrive" / "Documents" / "Nova_Dataset" / "300_P"
EVENTS_FILE = ROOT / "results" / "gaze_threshold_events_300.csv"

events = pd.read_csv(EVENTS_FILE)
events = events[events["threshold_deg"] == 10].copy()

# Read transcript while preserving the full utterance.
rows = []
with open(DATA / "300_TRANSCRIPT.csv", encoding="utf-8-sig") as f:
    next(f, None)

    for line in f:
        parts = line.strip().split(maxsplit=3)
        if len(parts) != 4:
            continue

        try:
            rows.append({
                "start_time": float(parts[0]),
                "stop_time": float(parts[1]),
                "speaker": parts[2],
                "utterance": parts[3],
            })
        except ValueError:
            continue

transcript = pd.DataFrame(rows)
aligned = []

for _, event in events.iterrows():
    start = event["start_time"]
    end = event["end_time"]

    overlaps = transcript[
        (transcript["start_time"] <= end)
        & (transcript["stop_time"] >= start)
    ]

    if overlaps.empty:
        speakers = "No transcript overlap"
        utterances = "Outside recorded transcript turns"
    else:
        speakers = "; ".join(overlaps["speaker"].astype(str))
        utterances = " | ".join(overlaps["utterance"].astype(str))

    aligned.append({
        "start_time": round(start, 3),
        "end_time": round(end, 3),
        "duration_seconds": round(event["duration_seconds"], 3),
        "mean_deviation_deg": round(event["mean_deviation_deg"], 2),
        "overlapping_speakers": speakers,
        "overlapping_utterances": utterances,
    })

result = pd.DataFrame(aligned)
output = ROOT / "results" / "aligned_gaze_events_300.csv"
result.to_csv(output, index=False)

print(result.to_string(index=False))
print(f"\nSaved to: {output}")
