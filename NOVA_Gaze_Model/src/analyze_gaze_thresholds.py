
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "OneDrive" / "Documents" / "Nova_Dataset" / "300_P"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

g = pd.read_csv(DATA / "300_CLNF_gaze.txt", skipinitialspace=True)

valid = (g["success"] == 1) & (g["confidence"] >= 0.80)
g = g.copy()
g["valid"] = valid

g["eye_x"] = (g["x_0"] + g["x_1"]) / 2
g["eye_y"] = (g["y_0"] + g["y_1"]) / 2
g["eye_z"] = (g["z_0"] + g["z_1"]) / 2

good = g.loc[g["valid"]]
reference = good[["eye_x", "eye_y", "eye_z"]].median().to_numpy()

vectors = g[["eye_x", "eye_y", "eye_z"]].to_numpy()
norms = np.linalg.norm(vectors, axis=1)
ref_norm = np.linalg.norm(reference)

cosine = np.full(len(g), np.nan)
usable = g["valid"].to_numpy() & (norms > 0)
cosine[usable] = (
    vectors[usable] @ reference
) / (norms[usable] * ref_norm)

g["deviation_deg"] = np.degrees(
    np.arccos(np.clip(cosine, -1, 1))
)

# Each frame is a candidate when deviation exceeds the threshold.
# Invalid frames and large time gaps split separate events.
timestamps = g["timestamp"].to_numpy()
valid_frames = g["valid"].to_numpy()
deviation = g["deviation_deg"].to_numpy()

all_events = []

for threshold in [5, 10, 15, 20]:
    candidate = valid_frames & (deviation >= threshold)
    start = None
    events = []

    for i in range(len(g)):
        continuous = (
            i > 0
            and np.isfinite(timestamps[i])
            and np.isfinite(timestamps[i - 1])
            and 0 < timestamps[i] - timestamps[i - 1] <= 0.10
        )

        if start is not None and (
            not candidate[i] or not continuous
        ):
            end = i - 1
            duration = timestamps[end] - timestamps[start]

            if duration >= 0.30:
                events.append({
                    "threshold_deg": threshold,
                    "start_time": timestamps[start],
                    "end_time": timestamps[end],
                    "duration_seconds": duration,
                    "mean_deviation_deg": np.nanmean(
                        deviation[start:end + 1]
                    ),
                })

            start = None

        if candidate[i] and start is None:
            start = i

    if start is not None:
        end = len(g) - 1
        duration = timestamps[end] - timestamps[start]

        if duration >= 0.30:
            events.append({
                "threshold_deg": threshold,
                "start_time": timestamps[start],
                "end_time": timestamps[end],
                "duration_seconds": duration,
                "mean_deviation_deg": np.nanmean(
                    deviation[start:end + 1]
                ),
            })

    all_events.extend(events)

events_df = pd.DataFrame(all_events)
events_path = OUT / "gaze_threshold_events_300.csv"
events_df.to_csv(events_path, index=False)

print("Candidate events lasting at least 0.30 seconds:")
if events_df.empty:
    print("No events met the duration criterion.")
else:
    print(
        events_df.groupby("threshold_deg")
        .size()
        .reindex([5, 10, 15, 20], fill_value=0)
        .rename("event_count")
        .to_string()
    )

print(f"\nSaved event details to: {events_path}")
