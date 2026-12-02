
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

# Project root: NOVA_Audio_Model/
# Keep this script in the same location as your existing downloader.
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://dcapswoz.ict.usc.edu/wwwdaicwoz"

TRAIN_CSV = RAW / "train_split_Depression_AVEC2017.csv"
DEV_CSV = RAW / "dev_split_Depression_AVEC2017.csv"

# None means download ALL participants listed in each split CSV.
TRAIN_LIMIT = None
DEV_LIMIT = None

session = requests.Session()
session.headers["User-Agent"] = "NOVA-Research-Audio-Downloader/1.0"


def participant_id_column(df):
    for col in df.columns:
        if col.strip().lower() == "participant_id":
            return col
    raise ValueError("CSV has no participant_ID column")


def download_audio(pid):
    """Download one participant ZIP and extract only their audio WAV."""
    output = RAW / f"{pid}_AUDIO.wav"

    if output.exists() and output.stat().st_size > 0:
        print(f"Already exists: {output.name}")
        return True

    url = f"{BASE_URL}/{pid}_P.zip"

    try:
        response = session.get(url, timeout=(20, 300))
        response.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            expected_name = f"{pid}_AUDIO.wav"

            matches = [
                name for name in archive.namelist()
                if Path(name).name == expected_name
            ]

            if not matches:
                print(f"Audio not found inside ZIP for participant {pid}")
                return False

            audio_bytes = archive.read(matches[0])

            if not audio_bytes:
                print(f"Empty audio for participant {pid}")
                return False

            output.write_bytes(audio_bytes)
            print(f"Downloaded: {output.name}")
            return True

    except requests.RequestException as exc:
        print(f"Download failed for {pid}: {exc}")

    except (zipfile.BadZipFile, OSError, KeyError) as exc:
        print(f"Extraction failed for {pid}: {exc}")

    return False


def process_split(csv_path, limit, split_name):
    if not csv_path.exists():
        print(f"\nMISSING CSV: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    id_col = participant_id_column(df)

    ids = (
        pd.to_numeric(df[id_col], errors="coerce")
        .dropna()
        .astype(int)
        .drop_duplicates()
        .tolist()
    )

    # Prioritize existing training recordings, then process the rest.
    if split_name == "train":
        existing_train = [
            pid for pid in ids
            if (RAW / f"{pid}_AUDIO.wav").exists()
            and (RAW / f"{pid}_AUDIO.wav").stat().st_size > 0
        ]

        remaining = [
            pid for pid in ids if pid not in existing_train
        ]

        ordered_ids = existing_train + remaining
    else:
        ordered_ids = ids

    # None = all participants; an integer applies a limit.
    ids = ordered_ids if limit is None else ordered_ids[:limit]

    print("\n" + "=" * 55)
    print(f"{split_name.upper()}: {len(ids)} participants")
    print("=" * 55)

    successes = 0
    failures = []

    for index, pid in enumerate(ids, start=1):
        print(f"\n[{index}/{len(ids)}] Participant {pid}")

        if download_audio(pid):
            successes += 1
        else:
            failures.append(pid)

    print(f"\n{split_name.upper()} DOWNLOAD SUMMARY")
    print(f"Participants listed: {len(ids)}")
    print(f"Recordings available: {successes}")
    print(f"Failed or unavailable: {len(failures)}")

    if failures:
        print("Failed participant IDs:", failures)

        failure_file = RAW / f"{split_name}_download_failures.txt"
        failure_file.write_text(
            "\n".join(map(str, failures)),
            encoding="utf-8"
        )
        print(f"Failure list saved to: {failure_file}")


if __name__ == "__main__":
    process_split(TRAIN_CSV, TRAIN_LIMIT, "train")
    process_split(DEV_CSV, DEV_LIMIT, "development")

    print("\nDownload pass finished.")
    print("Next run: python src/preflight_check.py")
