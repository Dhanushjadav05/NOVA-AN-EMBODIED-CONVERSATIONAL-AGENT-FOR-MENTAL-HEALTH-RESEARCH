
from pathlib import Path
import csv
import pandas as pd

# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW = PROJECT_DIR / "data" / "raw"
FEATURES = PROJECT_DIR / "data" / "features"
RESULTS = PROJECT_DIR / "results"

AUDIO_FEATURES = (
    Path.home()
    / "OneDrive"
    / "Documents"
    / "NOVA_Audio_Model"
    / "data"
    / "features"
)

SPLITS = {
    "train": "train_participant_features.csv",
    "development": "development_participant_features.csv",
}

MIN_CONFIDENCE = 0.80


# ============================================================
# READ FILES
# ============================================================

def read_numeric_file(path):
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return df


def read_transcript(path):
    """Read transcript rows while tolerating malformed lines."""
    rows = []

    with path.open("r", encoding="utf-8-sig") as file:
        next(file, None)

        for line_number, line in enumerate(file, start=2):
            parts = line.strip().split(maxsplit=3)

            if len(parts) != 4:
                continue

            start, stop, speaker, value = parts

            try:
                rows.append({
                    "start_time": float(start),
                    "stop_time": float(stop),
                    "speaker": speaker.strip(),
                    "value": value.strip(),
                })
            except ValueError:
                print(
                    f"  Invalid transcript timestamp "
                    f"on row {line_number}"
                )

    return pd.DataFrame(
        rows,
        columns=[
            "start_time",
            "stop_time",
            "speaker",
            "value",
        ],
    )


# ============================================================
# FEATURE EXTRACTION FOR ONE PARTICIPANT
# ============================================================

def extract_features(participant_dir):
    pid = int(participant_dir.name.split("_")[0])

    gaze_path = participant_dir / f"{pid}_CLNF_gaze.txt"
    pose_path = participant_dir / f"{pid}_CLNF_pose.txt"
    transcript_path = participant_dir / f"{pid}_TRANSCRIPT.csv"

    required = [gaze_path, pose_path, transcript_path]
    missing = [
        path.name for path in required
        if not path.is_file() or path.stat().st_size == 0
    ]

    if missing:
        raise FileNotFoundError(
            "Missing or empty files: " + ", ".join(missing)
        )

    gaze = read_numeric_file(gaze_path)
    pose = read_numeric_file(pose_path)
    transcript = read_transcript(transcript_path)

    gaze_required = {
        "success", "confidence",
        "x_0", "x_1", "y_0", "y_1", "z_0", "z_1",
    }
    pose_required = {"success", "confidence", "Rx", "Ry", "Rz"}

    if not gaze_required.issubset(gaze.columns):
        raise ValueError(
            f"Gaze columns missing: "
            f"{sorted(gaze_required - set(gaze.columns))}"
        )

    if not pose_required.issubset(pose.columns):
        raise ValueError(
            f"Pose columns missing: "
            f"{sorted(pose_required - set(pose.columns))}"
        )

    # Keep only successful, sufficiently confident gaze frames.
    valid = (
        (gaze["success"] == 1)
        & (gaze["confidence"] >= MIN_CONFIDENCE)
    )
    g = gaze.loc[valid].copy()

    if g.empty:
        raise ValueError("No valid gaze frames")

    # Average the two eye gaze vectors per frame.
    eye_x = (g["x_0"] + g["x_1"]) / 2
    eye_y = (g["y_0"] + g["y_1"]) / 2
    eye_z = (g["z_0"] + g["z_1"]) / 2

    features = {
        "participant_id": pid,
        "total_gaze_frames": len(gaze),
        "valid_gaze_frames": len(g),
        "valid_frame_ratio": len(g) / len(gaze),
        "mean_gaze_x": eye_x.mean(),
        "std_gaze_x": eye_x.std(),
        "mean_gaze_y": eye_y.mean(),
        "std_gaze_y": eye_y.std(),
        "mean_gaze_z": eye_z.mean(),
        "std_gaze_z": eye_z.std(),
        "mean_gaze_confidence": g["confidence"].mean(),
        "transcript_turns": len(transcript),
    }

    # Head rotation features, using valid pose frames.
    pose_valid = pose.loc[
        (pose["success"] == 1)
        & (pose["confidence"] >= MIN_CONFIDENCE)
    ]

    for column in ["Rx", "Ry", "Rz"]:
        values = pd.to_numeric(
            pose_valid[column], errors="coerce"
        ).dropna()

        features[f"mean_head_{column.lower()}"] = (
            values.mean() if not values.empty else float("nan")
        )
        features[f"std_head_{column.lower()}"] = (
            values.std() if not values.empty else float("nan")
        )

    if not transcript.empty:
        speakers = transcript["speaker"].str.strip()
        features["interviewer_turns"] = int(
            (speakers == "Ellie").sum()
        )
        features["participant_turns"] = int(
            (speakers == "Participant").sum()
        )
    else:
        features["interviewer_turns"] = 0
        features["participant_turns"] = 0

    return features


# ============================================================
# LOAD PARTICIPANT IDS
# ============================================================

def load_ids(filename):
    path = AUDIO_FEATURES / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing participant CSV: {path}"
        )

    df = pd.read_csv(path)

    if "participant_id" not in df.columns:
        raise ValueError(
            f"No participant_id column in {path}"
        )

    return list(dict.fromkeys(
        pd.to_numeric(df["participant_id"], errors="raise")
        .astype(int)
        .tolist()
    ))


# ============================================================
# PROCESS A SPLIT
# ============================================================

def process_split(split, filename):
    ids = load_ids(filename)

    print("\n" + "=" * 60)
    print(f"{split.upper()}: {len(ids)} participants")
    print("=" * 60)

    rows = []
    failures = []

    for index, pid in enumerate(ids, start=1):
        participant_dir = RAW / f"{pid}_P"
        print(f"\n[{index}/{len(ids)}] Participant {pid}")

        try:
            if not participant_dir.is_dir():
                raise FileNotFoundError(
                    f"Folder not found: {participant_dir}"
                )

            features = extract_features(participant_dir)
            rows.append(features)
            print("  Features extracted successfully")

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"  SKIPPED: {error}")

            failures.append({
                "split": split,
                "participant_id": pid,
                "error": error,
            })

    if not rows:
        raise RuntimeError(
            f"No usable gaze features extracted for {split}"
        )

    output = FEATURES / f"gaze_{split}_features.csv"
    pd.DataFrame(rows).to_csv(output, index=False)

    print(f"\nParticipants requested: {len(ids)}")
    print(f"Successfully extracted: {len(rows)}")
    print(f"Skipped: {len(failures)}")
    print(f"Saved features: {output}")

    return failures


# ============================================================
# MAIN
# ============================================================

def main():
    FEATURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    all_failures = []

    for split, filename in SPLITS.items():
        failures = process_split(split, filename)
        all_failures.extend(failures)

    report_path = RESULTS / "gaze_feature_extraction_failures.csv"

    with report_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["split", "participant_id", "error"],
        )
        writer.writeheader()
        writer.writerows(all_failures)

    print("\n" + "=" * 60)
    print("GAZE FEATURE EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"Failures: {len(all_failures)}")
    print(f"Failure report: {report_path}")
    print("Feature extraction finished.")


if __name__ == "__main__":
    main()
