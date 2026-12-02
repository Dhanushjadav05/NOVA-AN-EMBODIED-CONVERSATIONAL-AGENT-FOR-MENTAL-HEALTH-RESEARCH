
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path.home() / "OneDrive" / "Documents" / "Nova_Dataset"
PARTICIPANT_DIR = DATA_DIR / "300_P"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

gaze = pd.read_csv(
    PARTICIPANT_DIR / "300_CLNF_gaze.txt",
    skipinitialspace=True,
)
pose = pd.read_csv(
    PARTICIPANT_DIR / "300_CLNF_pose.txt",
    skipinitialspace=True,
)

# Parse transcript without splitting utterances into multiple columns.
rows = []
with open(
    PARTICIPANT_DIR / "300_TRANSCRIPT.csv",
    encoding="utf-8-sig",
) as file:
    next(file, None)
    for line in file:
        parts = line.strip().split(maxsplit=3)
        if len(parts) == 4:
            try:
                rows.append({
                    "start_time": float(parts[0]),
                    "stop_time": float(parts[1]),
                    "speaker": parts[2],
                    "value": parts[3],
                })
            except ValueError:
                pass

transcript = pd.DataFrame(rows)

# Use the average of the two eye-direction vectors.
gaze["eye_x"] = (gaze["x_0"] + gaze["x_1"]) / 2
gaze["eye_y"] = (gaze["y_0"] + gaze["y_1"]) / 2
gaze["eye_z"] = (gaze["z_0"] + gaze["z_1"]) / 2

valid = (gaze["success"] == 1) & (gaze["confidence"] >= 0.80)
good = gaze.loc[valid].copy()

# Relative deviation from the median valid gaze direction.
reference = good[["eye_x", "eye_y", "eye_z"]].median().to_numpy()
vectors = good[["eye_x", "eye_y", "eye_z"]].to_numpy()
norms = (vectors ** 2).sum(axis=1) ** 0.5
ref_norm = (reference ** 2).sum() ** 0.5

cosine = (vectors @ reference) / (norms * ref_norm)
cosine = cosine.clip(-1, 1)
good["deviation_deg"] = pd.Series(
    __import__("numpy").degrees(__import__("numpy").arccos(cosine)),
    index=good.index,
)

# Plot the whole recording.
fig, ax = plt.subplots(figsize=(15, 5))
ax.plot(good["timestamp"], good["deviation_deg"], linewidth=0.7)
ax.axhline(15, linestyle="--", label="Initial 15° candidate threshold")

# Mark transcript turns; labels are omitted to keep the plot readable.
for _, turn in transcript.iterrows():
    ax.axvspan(
        turn["start_time"],
        turn["stop_time"],
        alpha=0.08,
        color="grey",
    )

ax.set(
    title="Participant 300: Gaze-direction deviation over time",
    xlabel="Time (seconds)",
    ylabel="Deviation from median gaze direction (degrees)",
)
ax.legend()
fig.tight_layout()

output = OUTPUT_DIR / "gaze_timeline_300.png"
fig.savefig(output, dpi=160)
plt.close(fig)

print(f"Saved plot: {output}")
print(f"Valid gaze frames plotted: {len(good)}")
print(f"Transcript turns overlaid: {len(transcript)}")
