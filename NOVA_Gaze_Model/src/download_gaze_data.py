
import csv
import time
from pathlib import Path
from remotezip import RemoteZip

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

AUDIO_ROOT = (
    Path.home()
    / "OneDrive"
    / "Documents"
    / "NOVA_Audio_Model"
    / "data"
    / "features"
)

RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "results"

BASE_URL = "https://dcapswoz.ict.usc.edu/wwwdaicwoz"

FILES = [
    "_CLNF_gaze.txt",
    "_CLNF_pose.txt",
    "_TRANSCRIPT.csv",
]

MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 3


# ============================================================
# LOAD PARTICIPANT IDS
# ============================================================

def load_ids(filename):
    path = AUDIO_ROOT / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing audio feature CSV: {path}"
        )

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if "participant_id" not in (reader.fieldnames or []):
            raise ValueError(
                f"No participant_id column in {path}"
            )

        ids = []

        for row in reader:
            value = row.get("participant_id", "").strip()

            if value:
                ids.append(int(value))

    # Preserve order and remove duplicate IDs.
    return list(dict.fromkeys(ids))


# ============================================================
# CHECK WHETHER PARTICIPANT FILES ARE COMPLETE
# ============================================================

def missing_files(pid, folder):
    missing = []

    for suffix in FILES:
        path = folder / f"{pid}{suffix}"

        if not path.is_file() or path.stat().st_size == 0:
            missing.append(f"{pid}{suffix}")

    return missing


# ============================================================
# DOWNLOAD REQUIRED FILES FOR ONE PARTICIPANT
# ============================================================

def process_participant(pid, split):
    folder = RAW / f"{pid}_P"
    folder.mkdir(parents=True, exist_ok=True)

    missing = missing_files(pid, folder)

    if not missing:
        print(f"Already complete: {pid}")
        return "already_complete", ""

    url = f"{BASE_URL}/{pid}_P.zip"
    last_error = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        temporary_files = []

        try:
            print(
                f"[{split}] Participant {pid}, "
                f"attempt {attempt}/{MAX_ATTEMPTS}"
            )

            with RemoteZip(url) as archive:
                names_by_basename = {
                    Path(name).name: name
                    for name in archive.namelist()
                }

                absent = [
                    name for name in missing
                    if name not in names_by_basename
                ]

                if absent:
                    raise FileNotFoundError(
                        "Missing ZIP members: "
                        + ", ".join(absent)
                    )

                for filename in missing:
                    target = folder / filename
                    temp = target.with_suffix(
                        target.suffix + ".part"
                    )
                    temporary_files.append(temp)

                    member = names_by_basename[filename]

                    with archive.open(member) as source:
                        with temp.open("wb") as dest:
                            while True:
                                chunk = source.read(1024 * 1024)

                                if not chunk:
                                    break

                                dest.write(chunk)

                    if (
                        not temp.is_file()
                        or temp.stat().st_size == 0
                    ):
                        raise IOError(
                            f"Empty extracted file: {filename}"
                        )

                    # Replace the target only after successful extraction.
                    temp.replace(target)

                    print(
                        f"  Saved {filename} "
                        f"({target.stat().st_size:,} bytes)"
                    )

            # Verify all required files after extraction.
            still_missing = missing_files(pid, folder)

            if still_missing:
                raise IOError(
                    "Files still missing: "
                    + ", ".join(still_missing)
                )

            return "downloaded", ""

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            print(f"  Failed: {last_error}")

            # Remove incomplete temporary files, not completed files.
            for temp in temporary_files:
                temp.unlink(missing_ok=True)

            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_DELAY_SECONDS * attempt)

    return "failed", last_error


# ============================================================
# MAIN DOWNLOAD PROCESS
# ============================================================

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    splits = [
        ("train", "train_participant_features.csv"),
        ("development", "development_participant_features.csv"),
    ]

    report_path = REPORTS / "gaze_download_report.csv"
    results = []

    for split, filename in splits:
        ids = load_ids(filename)

        print("\n" + "=" * 55)
        print(f"{split.upper()}: {len(ids)} participants")
        print("=" * 55)

        for index, pid in enumerate(ids, start=1):
            print(f"\n[{index}/{len(ids)}]")

            status, error = process_participant(pid, split)

            results.append({
                "split": split,
                "participant_id": pid,
                "status": status,
                "error": error,
            })

            # Save the report after every participant so progress
            # isn't lost if the script is interrupted.
            with report_path.open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "split",
                        "participant_id",
                        "status",
                        "error",
                    ],
                )
                writer.writeheader()
                writer.writerows(results)

    print("\n" + "=" * 55)
    print("GAZE DOWNLOAD SUMMARY")
    print("=" * 55)
    print(f"Report: {report_path}")

    for status in (
        "downloaded",
        "already_complete",
        "failed",
    ):
        count = sum(
            result["status"] == status
            for result in results
        )
        print(f"{status}: {count}")

    print(f"Total attempted: {len(results)}")


if __name__ == "__main__":
    main()
