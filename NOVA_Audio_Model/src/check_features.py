
from pathlib import Path
import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
csv_path = project_dir / "data" / "features" / "participant_300_features.csv"

df = pd.read_csv(csv_path)

print("\n--- NOVA Feature Dataset Check ---")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head().to_string(index=False))

print("\nMissing values:", int(df.isna().sum().sum()))
print("Infinite values:", int(df.select_dtypes(include="number").isin([float("inf"), float("-inf")]).sum().sum()))

print("\nFeature columns:")
print(df.columns.tolist())

print("\nDataset check completed!")
