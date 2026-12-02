
from pathlib import Path
import json
import warnings

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FEATURES = ROOT / "data" / "features"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

for folder in (FEATURES, MODELS, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = RAW / "train_split_Depression_AVEC2017.csv"
DEV_FILE = RAW / "dev_split_Depression_AVEC2017.csv"

SEGMENT_SECONDS = 5
SR = 16000
RANDOM_STATE = 42


def load_labels(path):
    df = pd.read_csv(path)
    id_col = next(
        (c for c in df.columns if c.strip().lower() == "participant_id"),
        None,
    )
    if id_col is None:
        raise ValueError(f"No participant ID column in {path.name}")

    if "PHQ8_Binary" not in df.columns:
        raise ValueError(f"No PHQ8_Binary labels in {path.name}")

    df = df.rename(columns={id_col: "participant_id"})
    df["participant_id"] = pd.to_numeric(
        df["participant_id"], errors="coerce"
    )
    df = df.dropna(subset=["participant_id", "PHQ8_Binary"]).copy()
    df["participant_id"] = df["participant_id"].astype(int)
    df["PHQ8_Binary"] = pd.to_numeric(
        df["PHQ8_Binary"], errors="coerce"
    )
    df = df.dropna(subset=["PHQ8_Binary"]).copy()
    df["PHQ8_Binary"] = df["PHQ8_Binary"].astype(int)

    if df["participant_id"].duplicated().any():
        raise ValueError(f"Duplicate participant IDs in {path.name}")

    if not set(df["PHQ8_Binary"].unique()).issubset({0, 1}):
        raise ValueError(f"PHQ8_Binary must contain only 0/1 in {path.name}")

    return df


def segment_features(y, sr):
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    result = {
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "zcr_mean": float(np.mean(zcr)),
        "centroid_mean": float(np.mean(centroid)),
        "bandwidth_mean": float(np.mean(bandwidth)),
        "rolloff_mean": float(np.mean(rolloff)),
    }

    for i in range(13):
        result[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
        result[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

    return result


def extract_participant(pid):
    path = RAW / f"{pid}_AUDIO.wav"

    if not path.exists() or path.stat().st_size == 0:
        return None

    print(f"  Extracting participant {pid}...")

    try:
        y, sr = sf.read(path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)

        if len(y) == 0:
            print(f"  Empty audio: {pid}")
            return None

        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            sr = SR

        chunk_size = SEGMENT_SECONDS * sr
        chunks = []

        for start in range(0, len(y), chunk_size):
            chunk = y[start:start + chunk_size]

            if len(chunk) < sr:
                continue
            if np.sqrt(np.mean(chunk ** 2)) < 1e-5:
                continue

            try:
                chunks.append(segment_features(chunk, sr))
            except Exception as exc:
                print(f"    Skipped chunk for {pid}: {exc}")

        del y

        if not chunks:
            print(f"  No usable audio chunks: {pid}")
            return None

        frame = pd.DataFrame(chunks)
        row = {
            "participant_id": pid,
            "usable_segments": len(frame),
        }

        for col in frame.columns:
            row[f"{col}_overall_mean"] = float(frame[col].mean())
            row[f"{col}_overall_std"] = float(frame[col].std(ddof=0))

        return row

    except Exception as exc:
        print(f"  Could not process {pid}: {exc}")
        return None


def build_dataset(labels, split_name):
    # Only use participants whose WAVs are present.
    available_ids = set()
    for path in RAW.glob("*_AUDIO.wav"):
        prefix = path.name.split("_")[0]
        if prefix.isdigit() and path.stat().st_size > 0:
            available_ids.add(int(prefix))

    selected = labels[labels["participant_id"].isin(available_ids)].copy()

    print(
        f"\n{split_name}: {len(selected)} labelled participants "
        f"have non-empty WAV files."
    )

    rows = []
    for pid in selected["participant_id"].tolist():
        row = extract_participant(pid)
        if row is not None:
            rows.append(row)

    features_df = pd.DataFrame(rows)

    if features_df.empty:
        raise RuntimeError(f"No usable audio features for {split_name}.")

    # Merge labels only after successful feature extraction.
    df = features_df.merge(
        labels, on="participant_id", how="inner", validate="one_to_one"
    )

    output = FEATURES / f"{split_name}_participant_features.csv"
    df.to_csv(output, index=False)

    print(f"{split_name}: {len(df)} usable participants.")
    print("Label distribution:", df["PHQ8_Binary"].value_counts().to_dict())
    print("Saved features:", output)

    return df


def main():
    train_labels = load_labels(TRAIN_FILE)
    dev_labels = load_labels(DEV_FILE)

    # Explicitly prevent train/development participant overlap.
    overlap = set(train_labels["participant_id"]) & set(
        dev_labels["participant_id"]
    )
    if overlap:
        raise RuntimeError(f"Train/development overlap: {sorted(overlap)}")

    print("Building training features...")
    train_df = build_dataset(train_labels, "train")

    print("\nBuilding development features...")
    dev_df = build_dataset(dev_labels, "development")

    if train_df["PHQ8_Binary"].nunique() < 2:
        raise RuntimeError(
            "Training data has only one label class. "
            "More labelled training participants are required."
        )

    if dev_df["PHQ8_Binary"].nunique() < 2:
        raise RuntimeError(
            "Development data has only one label class. "
            "Evaluation metrics need both label classes."
        )

    excluded = {
        "participant_id",
        "usable_segments",
        "PHQ8_Binary",
        "PHQ8_Score",
        "Gender",
        "PHQ8_NoInterest",
        "PHQ8_Depressed",
        "PHQ8_Sleep",
        "PHQ8_Tired",
        "PHQ8_Appetite",
        "PHQ8_Failure",
        "PHQ8_Concentrating",
        "PHQ8_Moving",
    }

    feature_cols = [
        c for c in train_df.columns
        if c not in excluded and c in dev_df.columns
    ]

    if not feature_cols:
        raise RuntimeError("No matching feature columns between train and dev.")

    X_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    y_train = train_df["PHQ8_Binary"]
    X_dev = dev_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    y_dev = dev_df["PHQ8_Binary"]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])

    print("\nTraining logistic regression baseline...")
    model.fit(X_train, y_train)

    pred = model.predict(X_dev)
    prob = model.predict_proba(X_dev)[:, 1]

    metrics = {
        "task": "DAIC-WOZ PHQ-8 binary classification",
        "train_participants_used": int(len(train_df)),
        "development_participants_used": int(len(dev_df)),
        "features": int(len(feature_cols)),
        "train_label_distribution": {
            str(k): int(v)
            for k, v in y_train.value_counts().sort_index().items()
        },
        "development_label_distribution": {
            str(k): int(v)
            for k, v in y_dev.value_counts().sort_index().items()
        },
        "accuracy": float(accuracy_score(y_dev, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_dev, pred)),
        "f1_binary": float(f1_score(y_dev, pred, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(
            y_dev, pred, labels=[0, 1]
        ).tolist(),
        "warning": (
            "Small development sample; metrics may be unstable. "
            "These results do not validate PTSD, anxiety, or stuttering detection."
        ),
    }

    if y_dev.nunique() == 2:
        metrics["development_auroc"] = float(roc_auc_score(y_dev, prob))

    print("\n--- DEVELOPMENT EVALUATION ---")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:")
    print(classification_report(y_dev, pred, zero_division=0))

    with open(RESULTS / "development_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    predictions = dev_df[["participant_id", "PHQ8_Binary"]].copy()
    predictions["predicted_label"] = pred
    predictions["probability_class_1"] = prob
    predictions.to_csv(RESULTS / "development_predictions.csv", index=False)

    joblib.dump({
        "model": model,
        "feature_columns": feature_cols,
        "target": "PHQ8_Binary",
        "description": "Research baseline; not a clinical diagnostic tool.",
    }, MODELS / "nova_audio_baseline.joblib")

    print("\nSaved model:", MODELS / "nova_audio_baseline.joblib")
    print("Saved metrics:", RESULTS / "development_metrics.json")
    print("Saved predictions:", RESULTS / "development_predictions.csv")
    print("\nPipeline finished successfully.")


if __name__ == "__main__":
    main()
