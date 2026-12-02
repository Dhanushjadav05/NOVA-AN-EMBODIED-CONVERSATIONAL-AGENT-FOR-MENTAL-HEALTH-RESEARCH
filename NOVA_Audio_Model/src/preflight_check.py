
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

SPLITS = {
    "Train": "train_split_Depression_AVEC2017.csv",
    "Development": "dev_split_Depression_AVEC2017.csv",
    "Test": "test_split_Depression_AVEC2017.csv",
}


def find_id_column(df):
    return next(
        (c for c in df.columns if c.lower() == "participant_id"),
        None,
    )


print("=" * 60)
print("NOVA AUDIO PIPELINE - PREFLIGHT CHECK")
print("=" * 60)

split_ids = {}
all_ok = True

for split, filename in SPLITS.items():
    path = RAW / filename
    print(f"\n--- {split} ---")

    if not path.exists():
        print(f"ERROR: Missing CSV: {filename}")
        all_ok = False
        continue

    df = pd.read_csv(path)
    id_col = find_id_column(df)

    if id_col is None:
        print("ERROR: No participant ID column found.")
        all_ok = False
        continue

    ids = pd.to_numeric(df[id_col], errors="coerce").dropna().astype(int)
    split_ids[split] = set(ids)

    print("Participants listed:", len(ids))
    print("ID column:", id_col)

    if split in ("Train", "Development"):
        if "PHQ8_Binary" not in df.columns:
            print("ERROR: PHQ8_Binary label column missing.")
            all_ok = False
        else:
            labels = pd.to_numeric(df["PHQ8_Binary"], errors="coerce")
            missing_labels = int(labels.isna().sum())
            print("Missing binary labels:", missing_labels)

            if missing_labels:
                all_ok = False

            valid_labels = set(labels.dropna().unique())
            if not valid_labels.issubset({0, 1}):
                print("ERROR: Unexpected binary label values:", valid_labels)
                all_ok = False

        missing_audio = [
            pid for pid in ids
            if not (RAW / f"{pid}_AUDIO.wav").is_file()
            or (RAW / f"{pid}_AUDIO.wav").stat().st_size == 0
        ]

        found = len(ids) - len(missing_audio)
        print("Audio files found:", found)
        print("Audio files missing:", len(missing_audio))

        if missing_audio:
            print("Missing participant IDs:", missing_audio)

            if split == "Train":
                print("ERROR: Training audio is mandatory.")
                all_ok = False
            else:
                print(
                    "WARNING: Missing development audio will be excluded "
                    "if the training pipeline filters unavailable WAVs."
                )

    else:
        print("Test labels are not checked; this CSV may not contain them.")

print("\n--- Split overlap check ---")
for a, b in [
    ("Train", "Development"),
    ("Train", "Test"),
    ("Development", "Test"),
]:
    if a in split_ids and b in split_ids:
        overlap = split_ids[a] & split_ids[b]
        print(f"{a} vs {b}: {len(overlap)} overlapping IDs")
        if overlap:
            all_ok = False

print("\n" + "=" * 60)
if all_ok:
    print("PREFLIGHT PASSED: No fatal preflight errors found.")
    print("Check warnings before proceeding to training.")
else:
    print("PREFLIGHT FAILED: Fix the errors listed above.")
print("=" * 60)