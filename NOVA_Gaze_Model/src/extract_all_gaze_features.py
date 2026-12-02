
import csv
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------
# PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "results"

AUDIO_FEATURES = (
    Path.home()
    / "OneDrive"
    / "Documents"
    / "NOVA_Audio_Model"
    / "data"
    / "features"
)

WINDOW_SECONDS = 5.0
MIN_CONFIDENCE = 0.80

FEATURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# TRANSCRIPT READER
# DAIC-WOZ transcript files are whitespace-delimited.
# Split only the first three separators so the entire
# utterance remains intact.
# --------------------------------------------------

def read_transcript(path):
    turns = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as file:
        for line in file:
            parts = line.strip().split(maxsplit=3)

            if len(parts) < 4:
                continue

            try:
                start = float(parts[0])
                stop = float(parts[1])
            except ValueError:
                # Skip the header or malformed lines.
                continue

            if stop < start:
                continue

            turns.append({
                "start": start,
                "stop": stop,
                "speaker": parts[2].strip().lower(),
                "text": parts[3],
            })

    return turns


# --------------------------------------------------
# LOAD EXISTING AUDIO TRAIN / DEVELOPMENT SPLITS
# Preserve the original participant-level split.
# --------------------------------------------------

def load_split(filename, split_name):
    path = AUDIO_FEATURES / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Audio feature file not found: {path}"
        )

    df = pd.read_csv(path)

    required = {
        "participant_id",
        "PHQ8_Binary",
        "PHQ8_Score",
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"{path} must contain columns: {sorted(required)}"
        )

    df = df.drop_duplicates(
        subset=["participant_id"],
        keep="first"
    )

    labels = {}

    for _, row in df.iterrows():
        if pd.isna(row["participant_id"]):
            continue

        pid = int(row["participant_id"])

        labels[pid] = {
            "split": split_name,
            "PHQ8_Binary": row["PHQ8_Binary"],
            "PHQ8_Score": row["PHQ8_Score"],
        }

    return labels


# --------------------------------------------------
# READ GAZE AND POSE TABLES
# IMPORTANT: Both files are comma-separated, not
# whitespace-separated. skipinitialspace handles the
# spaces following commas in their headers and values.
# --------------------------------------------------

def read_gaze_pose(gaze_path, pose_path, pid):
    gaze = pd.read_csv(
        gaze_path,
        skipinitialspace=True
    )

    pose = pd.read_csv(
        pose_path,
        skipinitialspace=True
    )

    # Remove any accidental spaces from column names.
    gaze.columns = gaze.columns.str.strip()
    pose.columns = pose.columns.str.strip()

    required_gaze = {
        "frame",
        "timestamp",
        "confidence",
        "success",
        "x_0",
        "y_0",
        "z_0",
        "x_1",
        "y_1",
        "z_1",
    }

    required_pose = {
        "frame",
        "Rx",
        "Ry",
        "Rz",
    }

    missing_gaze = required_gaze - set(gaze.columns)
    missing_pose = required_pose - set(pose.columns)

    if missing_gaze:
        raise ValueError(
            f"Participant {pid}: missing gaze columns "
            f"{sorted(missing_gaze)}"
        )

    if missing_pose:
        raise ValueError(
            f"Participant {pid}: missing pose columns "
            f"{sorted(missing_pose)}"
        )

    gaze_numeric = list(required_gaze)
    pose_numeric = list(required_pose)

    for col in gaze_numeric:
        gaze[col] = pd.to_numeric(
            gaze[col],
            errors="coerce"
        )

    for col in pose_numeric:
        pose[col] = pd.to_numeric(
            pose[col],
            errors="coerce"
        )

    gaze = (
        gaze.dropna(subset=["frame", "timestamp"])
        .drop_duplicates(subset=["frame"], keep="first")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    pose = (
        pose.dropna(subset=["frame"])
        .drop_duplicates(subset=["frame"], keep="first")
    )

    # Join head pose to gaze using the frame identifier.
    gaze = gaze.merge(
        pose[["frame", "Rx", "Ry", "Rz"]],
        on="frame",
        how="left",
        validate="one_to_one",
    )

    return gaze


# --------------------------------------------------
# EXTRACT FEATURES FOR ONE PARTICIPANT
# --------------------------------------------------

def extract_participant(pid, labels):
    folder = RAW / f"{pid}_P"

    gaze_path = folder / f"{pid}_CLNF_gaze.txt"
    pose_path = folder / f"{pid}_CLNF_pose.txt"
    transcript_path = folder / f"{pid}_TRANSCRIPT.csv"

    for path in (gaze_path, pose_path, transcript_path):
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing or empty file: {path}"
            )

    gaze = read_gaze_pose(
        gaze_path,
        pose_path,
        pid
    )

    if gaze.empty:
        raise ValueError(
            f"Participant {pid}: no valid timestamped gaze rows"
        )

    # Average the two eye-direction vectors.
    gaze["gx"] = (gaze["x_0"] + gaze["x_1"]) / 2.0
    gaze["gy"] = (gaze["y_0"] + gaze["y_1"]) / 2.0
    gaze["gz"] = (gaze["z_0"] + gaze["z_1"]) / 2.0

    norm = np.sqrt(
        gaze["gx"] ** 2
        + gaze["gy"] ** 2
        + gaze["gz"] ** 2
    )

    norm = norm.replace(0, np.nan)

    gaze["gx"] = gaze["gx"] / norm
    gaze["gy"] = gaze["gy"] / norm
    gaze["gz"] = gaze["gz"] / norm

    # Keep frames that pass the quality filters.
    valid_mask = (
        gaze["success"].eq(1)
        & gaze["confidence"].ge(MIN_CONFIDENCE)
        & gaze[["gx", "gy", "gz"]].notna().all(axis=1)
    )

    valid_gaze = gaze.loc[valid_mask].copy()

    if valid_gaze.empty:
        raise ValueError(
            f"Participant {pid}: no gaze frames passed "
            f"the quality filters"
        )

    # Reference direction: normalized median eye direction.
    center = valid_gaze[
        ["gx", "gy", "gz"]
    ].median().to_numpy(dtype=float)

    center_norm = np.linalg.norm(center)

    if not np.isfinite(center_norm) or center_norm == 0:
        raise ValueError(
            f"Participant {pid}: invalid reference direction"
        )

    center = center / center_norm

    vectors = valid_gaze[
        ["gx", "gy", "gz"]
    ].to_numpy(dtype=float)

    dot_products = np.clip(
        vectors @ center,
        -1.0,
        1.0
    )

    valid_gaze["deviation_deg"] = np.degrees(
        np.arccos(dot_products)
    )

    # Duration is determined from the timestamped frames.
    duration = float(gaze["timestamp"].max())

    if duration <= 0:
        raise ValueError(
            f"Participant {pid}: invalid recording duration"
        )

    turns = read_transcript(transcript_path)

    rows = []
    start = 0.0

    while start < duration:
        end = min(
            start + WINDOW_SECONDS,
            duration + 1e-9
        )

        all_window = gaze.loc[
            (gaze["timestamp"] >= start)
            & (gaze["timestamp"] < end)
        ]

        window = valid_gaze.loc[
            (valid_gaze["timestamp"] >= start)
            & (valid_gaze["timestamp"] < end)
        ]

        overlaps = [
            turn for turn in turns
            if turn["start"] < end
            and turn["stop"] > start
        ]

        interviewer_speaking = any(
            turn["speaker"] in {"ellie", "interviewer"}
            for turn in overlaps
        )

        participant_speaking = any(
            turn["speaker"] in {"participant", "participant:"}
            for turn in overlaps
        )

        deviation = window["deviation_deg"]

        row = {
            "participant_id": pid,
            "split": labels["split"],
            "window_start": round(start, 3),
            "window_end": round(end, 3),

            "total_frames": len(all_window),
            "valid_frames": len(window),

            "valid_frame_ratio": (
                len(window) / len(all_window)
                if len(all_window) > 0
                else 0.0
            ),

            "mean_deviation_deg": deviation.mean(),
            "std_deviation_deg": deviation.std(),

            "mean_gaze_confidence": (
                window["confidence"].mean()
            ),

            "fraction_above_5_deg": (
                (deviation > 5).mean()
                if len(window) > 0
                else np.nan
            ),

            "fraction_above_10_deg": (
                (deviation > 10).mean()
                if len(window) > 0
                else np.nan
            ),

            "fraction_above_15_deg": (
                (deviation > 15).mean()
                if len(window) > 0
                else np.nan
            ),

            "mean_head_rx": window["Rx"].mean(),
            "std_head_rx": window["Rx"].std(),

            "mean_head_ry": window["Ry"].mean(),
            "std_head_ry": window["Ry"].std(),

            "mean_head_rz": window["Rz"].mean(),
            "std_head_rz": window["Rz"].std(),

            "interviewer_speaking": int(
                interviewer_speaking
            ),

            "participant_speaking": int(
                participant_speaking
            ),

            "any_transcript_overlap": int(
                bool(overlaps)
            ),

            "PHQ8_Binary": labels["PHQ8_Binary"],
            "PHQ8_Score": labels["PHQ8_Score"],
        }

        rows.append(row)
        start += WINDOW_SECONDS

    status = {
        "participant_id": pid,
        "split": labels["split"],
        "status": "success",
        "gaze_frames": len(gaze),
        "valid_gaze_frames": len(valid_gaze),
        "windows": len(rows),
        "error": "",
    }

    return rows, status


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():
    train = load_split(
        "train_participant_features.csv",
        "train"
    )

    development = load_split(
        "development_participant_features.csv",
        "development"
    )

    all_rows = {
        "train": [],
        "development": [],
    }

    report = []

    splits = [
        ("train", train),
        ("development", development),
    ]

    for split_name, participants in splits:
        print(f"\n{'=' * 55}")
        print(
            f"{split_name.upper()}: "
            f"{len(participants)} participants"
        )
        print(f"{'=' * 55}")

        for index, (pid, labels) in enumerate(
            participants.items(),
            start=1
        ):
            print(
                f"\n[{index}/{len(participants)}] "
                f"Participant {pid}"
            )

            try:
                rows, status = extract_participant(
                    pid,
                    labels
                )

                all_rows[split_name].extend(rows)

                print(
                    f"  Success: {len(rows)} windows "
                    f"from {status['valid_gaze_frames']} "
                    f"valid frames"
                )

            except Exception as exc:
                status = {
                    "participant_id": pid,
                    "split": split_name,
                    "status": "failed",
                    "gaze_frames": 0,
                    "valid_gaze_frames": 0,
                    "windows": 0,
                    "error": (
                        f"{type(exc).__name__}: {exc}"
                    ),
                }

                print(f"  FAILED: {status['error']}")

            report.append(status)

    # Save separate split files.
    for split_name, rows in all_rows.items():
        output_path = (
            FEATURES / f"gaze_windows_{split_name}.csv"
        )

        if rows:
            pd.DataFrame(rows).to_csv(
                output_path,
                index=False
            )
        else:
            print(
                f"\nWARNING: No feature rows for "
                f"{split_name}; no CSV written."
            )
            continue

        print(
            f"\nSaved {output_path}: "
            f"{len(rows)} windows"
        )

    # Save participant-level processing report.
    report_path = RESULTS / "gaze_extraction_report.csv"

    pd.DataFrame(report).to_csv(
        report_path,
        index=False
    )

    print(f"\nSaved report: {report_path}")

    report_df = pd.DataFrame(report)

    print("\nParticipant processing summary:")

    print(
        report_df.groupby(
            ["split", "status"]
        ).size().to_string()
    )

    failed = report_df[
        report_df["status"] == "failed"
    ]

    if not failed.empty:
        print("\nFailed participants:")
        print(
            failed[
                ["participant_id", "split", "error"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()