
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = (
    Path.home() / "OneDrive" / "Documents" / "Nova_Dataset"
)

# Initial heuristic settings, to be validated before research claims.
MIN_CONFIDENCE = 0.80
MIN_EVENT_SECONDS = 0.30


def read_numeric_file(path):
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return df


def read_transcript(path):
    rows = []

    with open(path, "r", encoding="utf-8-sig") as file:
        next(file, None)

        for line in file:
            parts = line.strip().split(maxsplit=3)
            if len(parts) != 4:
                continue

            try:
                rows.append({
                    "start_time": float(parts[0]),
                    "stop_time": float(parts[1]),
                    "speaker": parts[2].strip(),
                    "value": parts[3].strip(),
                })
            except ValueError:
                continue

    return pd.DataFrame(rows)


def process_participant(folder):
    pid = folder.name.split("_")[0]

    gaze = read_numeric_file(folder / f"{pid}_CLNF_gaze.txt")
    pose = read_numeric_file(folder / f"{pid}_CLNF_pose.txt")
    transcript = read_transcript(folder / f"{pid}_TRANSCRIPT.csv")

    # Join pose by frame, rather than assuming every row is aligned.
    pose_columns = ["frame", "Rx", "Ry", "Rz", "success", "confidence"]
    pose_small = pose[pose_columns].copy()

    frames = gaze.merge(
        pose_small,
        on="frame",
        how="left",
        suffixes=("_gaze", "_pose"),
    )

    valid = (
        (frames["success_gaze"] == 1)
        & (frames["confidence_gaze"] >= MIN_CONFIDENCE)
        & frames["x_0"].notna()
        & frames["y_0"].notna()
        & frames["x_1"].notna()
        & frames["y_1"].notna()
    )

    frames["valid"] = valid

    # A change in the eye-direction vector can flag a candidate event.
    # This is not yet a calibrated "looking away from screen" detector.
    frames["eye_x"] = (frames["x_0"] + frames["x_1"]) / 2
    frames["eye_y"] = (frames["y_0"] + frames["y_1"]) / 2
    frames["eye_z"] = (frames["z_0"] + frames["z_1"]) / 2

    # Initial neutral reference: median gaze direction across valid frames.
    # It is participant-specific and should be treated as a heuristic.
    good = frames.loc[frames["valid"]]
    if good.empty:
        print(f"Participant {pid}: no valid gaze frames; skipping.")
        return []

    neutral = good[["eye_x", "eye_y", "eye_z"]].median()

    # Angular deviation from the participant's median gaze vector.
    vector = frames[["eye_x", "eye_y", "eye_z"]].to_numpy(dtype=float)
    reference = neutral.to_numpy(dtype=float)

    vector_norm = np.linalg.norm(vector, axis=1)
    ref_norm = np.linalg.norm(reference)

    cosine = np.full(len(frames), np.nan)
    usable = frames["valid"].to_numpy() & (vector_norm > 0) & (ref_norm > 0)
    cosine[usable] = (
        vector[usable] @ reference
    ) / (vector_norm[usable] * ref_norm)
    cosine = np.clip(cosine, -1.0, 1.0)

    frames["gaze_deviation_deg"] = np.degrees(np.arccos(cosine))

    # Use a preliminary threshold only to generate candidates.
    # It must be checked visually/calibrated before interpreting direction.
    frames["candidate_away"] = (
        frames["valid"] & (frames["gaze_deviation_deg"] >= 15.0)
    )

    # Break events at invalid frames or gaps in timestamps.
    timestamps = frames["timestamp"].to_numpy(dtype=float)
    candidate = frames["candidate_away"].fillna(False).to_numpy()

    event_id = 0
    in_event = False
    start_idx = None
    events = []

    for i in range(len(frames)):
        continuous = (
            i > 0
            and np.isfinite(timestamps[i])
            and np.isfinite(timestamps[i - 1])
            and 0 < timestamps[i] - timestamps[i - 1] <= 0.10
        )

        if not candidate[i] or (i > 0 and not continuous):
            if in_event:
                end_idx = i - 1
                duration = timestamps[end_idx] - timestamps[start_idx]
                if duration >= MIN_EVENT_SECONDS:
                    event_id += 1
                    events.append((start_idx, end_idx, duration, event_id))
                in_event = False
                start_idx = None

        if candidate[i] and not in_event:
            in_event = True
            start_idx = i

    if in_event:
        end_idx = len(frames) - 1
        duration = timestamps[end_idx] - timestamps[start_idx]
        if duration >= MIN_EVENT_SECONDS:
            event_id += 1
            events.append((start_idx, end_idx, duration, event_id))

    output_rows = []

    for start_idx, end_idx, duration, event_id in events:
        start_time = float(timestamps[start_idx])
        end_time = float(timestamps[end_idx])

        # Find transcript turns overlapping the event.
        if not transcript.empty:
            overlapping = transcript[
                (transcript["start_time"] <= end_time)
                & (transcript["stop_time"] >= start_time)
            ]
        else:
            overlapping = pd.DataFrame()

        speakers = "; ".join(overlapping["speaker"].astype(str).tolist())
        utterances = " | ".join(overlapping["value"].astype(str).tolist())

        output_rows.append({
            "participant_id": int(pid),
            "event_id": event_id,
            "start_time": round(start_time, 3),
            "end_time": round(end_time, 3),
            "duration_seconds": round(float(duration), 3),
            "mean_gaze_deviation_deg": round(
                float(frames.loc[start_idx:end_idx, "gaze_deviation_deg"].mean()), 3
            ),
            "overlapping_speakers": speakers,
            "overlapping_utterances": utterances,
        })

    print(
        f"Participant {pid}: {len(events)} candidate gaze events; "
        f"{len(output_rows)} retained by duration threshold."
    )
    return output_rows


def main():
    participant_folder = DATA_DIR / "300_P"
    if not participant_folder.exists():
        raise FileNotFoundError(participant_folder)

    rows = process_participant(participant_folder)

    output = PROJECT_DIR / "results" / "gaze_events_300.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "participant_id", "event_id", "start_time", "end_time",
        "duration_seconds", "mean_gaze_deviation_deg",
        "overlapping_speakers", "overlapping_utterances",
    ]

    pd.DataFrame(rows, columns=columns).to_csv(output, index=False)
    print(f"Saved event table: {output}")


if __name__ == "__main__":
    main()
