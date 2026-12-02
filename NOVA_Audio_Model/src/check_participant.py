
from pathlib import Path
import pandas as pd

raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"

files = {
    "Train": "train_split_Depression_AVEC2017.csv",
    "Development": "dev_split_Depression_AVEC2017.csv",
    "Test": "test_split_Depression_AVEC2017.csv",
}

target_id = 300

for split_name, filename in files.items():
    path = raw_dir / filename

    if not path.exists():
        print(f"{split_name}: file not found")
        continue

    df = pd.read_csv(path)

    # Handle differences in column capitalization.
    id_column = next(
        (col for col in df.columns if col.lower() == "participant_id"),
        None,
    )

    if id_column is None:
        print(f"{split_name}: no participant ID column")
        continue

    ids = pd.to_numeric(df[id_column], errors="coerce")
    match = df.loc[ids == target_id]

    if match.empty:
        print(f"{split_name}: participant 300 not found")
    else:
        print(f"\n{split_name}: participant 300 FOUND")
        print(match.to_string(index=False))

print("\nCheck completed.")
