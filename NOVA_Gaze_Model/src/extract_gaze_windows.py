
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "OneDrive" / "Documents" / "Nova_Dataset" / "300_P"
WINDOW_SECONDS = 5.0


def read_transcript(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        next(f, None)
        for line in f:
            p = line.strip().split(maxsplit=3)
            if len(p) != 4:
                continue
            try:
                rows.append({
                    "start_time": float(p[0]),
                    "stop_time": float(p[1]),
                    "speaker": p[2].strip(),
                    "utterance": p[3].strip(),
                })
            except ValueError:
                continue
    return pd.DataFrame(rows)


def main():
    gaze = pd.read_csv(DATA / "300_CLNF_gaze.txt", skipinitialspace=True)
    pose = pd.read_csv(DATA / "300_CLNF_pose.txt", skipinitialspace=True)
    transcript = read_transcript(DATA / "300_TRANSCRIPT.csv")

    gaze.columns = gaze.columns.str.strip()
    pose.columns = pose.columns.str.strip()

    # Join pose by frame ID.
    pose = pose[["frame", "success", "confidence", "Rx", "Ry", "Rz"]]
    df = gaze.merge(pose, on="frame", suffixes=("_gaze", "_pose"))

    df["valid"] = (
        (df["success_gaze"] == 1)
        & (df["confidence_gaze"] >= 0.80)
    )

    df["eye_x"] = (df["x_0"] + df["x_1"]) / 2
    df["eye_y"] = (df["y_0"] + df["y_1"]) / 2
    df["eye_z"] = (df["z_0"] + df["z_1"]) / 2

    good = df.loc[df["valid"]]
    reference = good[["eye_x", "eye_y", "eye_z"]].median().to_numpy()
    vectors = df[["eye_x", "eye_y", "eye_z"]].to_numpy()
    norms = np.linalg.norm(vectors, axis=1)
    ref_norm = np.linalg.norm(reference)

    cosine = np.full(len(df), np.nan)
    usable = df["valid"].to_numpy() & (norms > 0)
    cosine[usable] = (
        vectors[usable] @ reference
    ) / (norms[usable] * ref_norm)

    df["deviation_deg"] = np.degrees(
        np.arccos(np.clip(cosine, -1, 1))
    )

    df["window_start"] = (
        np.floor(df["timestamp"] / WINDOW_SECONDS) * WINDOW_SECONDS
    )

    rows = []
    for start, chunk in df.groupby("window_start", sort=True):
        valid = chunk[chunk["valid"]]
        if valid.empty:
            continue

        row = {
            "participant_id": 300,
            "window_start": start,
            "window_end": start + WINDOW_SECONDS,
            "total_frames": len(chunk),
            "valid_frames": len(valid),
            "valid_frame_ratio": len(valid) / len(chunk),
            "mean_deviation_deg": valid["deviation_deg"].mean(),
            "std_deviation_deg": valid["deviation_deg"].std(),
            "mean_gaze_confidence": valid["confidence_gaze"].mean(),
        }

        for threshold in [5, 10, 15]:
            row[f"fraction_above_{threshold}_deg"] = (
                valid["deviation_deg"] >= threshold
            ).mean()

        for axis in ["Rx", "Ry", "Rz"]:
            values = valid[axis].dropna()
            row[f"mean_head_{axis.lower()}"] = (
                values.mean() if len(values) else np.nan
            )
            row[f"std_head_{axis.lower()}"] = (
                values.std() if len(values) else np.nan
            )

        end = start + WINDOW_SECONDS
        overlapping = transcript[
            (transcript["start_time"] < end)
            & (transcript["stop_time"] > start)
        ]

        speakers = set(overlapping["speaker"]) if not overlapping.empty else set()
        row["interviewer_speaking"] = int("Ellie" in speakers)
        row["participant_speaking"] = int("Participant" in speakers)
        row["any_transcript_overlap"] = int(not overlapping.empty)

        rows.append(row)

    output = ROOT / "data" / "features" / "gaze_windows_300.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)

    print("Window feature extraction completed.")
    print("Windows:", len(result))
    print(result.head(10).to_string(index=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
