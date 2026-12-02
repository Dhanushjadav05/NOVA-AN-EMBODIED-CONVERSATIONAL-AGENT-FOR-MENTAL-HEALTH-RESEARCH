
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

files = {
    "Train": "train_split_Depression_AVEC2017.csv",
    "Development": "dev_split_Depression_AVEC2017.csv",
    "Test": "test_split_Depression_AVEC2017.csv",
}

all_ids = {}

for split_name, filename in files.items():
    path = RAW_DIR / filename

    print(f"\n{'=' * 45}")
    print(f"{split_name} split")

    if not path.exists():
        print(f"FILE NOT FOUND: {path}")
        continue

    df = pd.read_csv(path)
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    if "Participant_ID" in df.columns:
        ids = df["Participant_ID"].tolist()
        all_ids[split_name] = set(ids)
        print("Participant IDs:", ids[:10])

    if "PHQ8_Binary" in df.columns:
        print("\nPHQ8_Binary label counts:")
        print(df["PHQ8_Binary"].value_counts(dropna=False).sort_index())

    if "PHQ8_Score" in df.columns:
        print("\nPHQ8_Score summary:")
        print(df["PHQ8_Score"].describe())

print("\n--- Split overlap check ---")
names = list(all_ids)

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        overlap = all_ids[names[i]] & all_ids[names[j]]
        print(f"{names[i]} vs {names[j]}: {len(overlap)} overlapping IDs")

print("\nInspection completed.")
