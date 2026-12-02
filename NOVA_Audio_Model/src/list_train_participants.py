
from pathlib import Path
import pandas as pd

raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
csv_path = raw_dir / "train_split_Depression_AVEC2017.csv"

df = pd.read_csv(csv_path)

id_column = next(
    col for col in df.columns
    if col.lower() == "participant_id"
)

print("Training participants:", len(df))
print("\nFirst 20 training participants:")
print(df[id_column].head(20).to_list())

if "PHQ8_Binary" in df.columns:
    print("\nTraining label counts:")
    print(df["PHQ8_Binary"].value_counts(dropna=False).sort_index())
