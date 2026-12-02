
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "valid_frame_ratio",
    "mean_deviation_deg",
    "std_deviation_deg",
    "mean_gaze_confidence",
    "fraction_above_5_deg",
    "fraction_above_10_deg",
    "fraction_above_15_deg",
    "mean_head_rx",
    "std_head_rx",
    "mean_head_ry",
    "std_head_ry",
    "mean_head_rz",
    "std_head_rz",
    "interviewer_speaking",
    "participant_speaking",
    "any_transcript_overlap",
]

TARGET = "PHQ8_Binary"


def load_participant_table(split):
    path = FEATURES / f"gaze_windows_{split}.csv"
    df = pd.read_csv(path)

    required = {
        "participant_id",
        TARGET,
        *FEATURE_COLUMNS,
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {sorted(missing)}"
        )

    # Convert non-numeric feature values to missing values.
    for col in FEATURE_COLUMNS + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Exclude windows whose labels are unavailable.
    df = df.dropna(subset=[TARGET])

    # Every participant must have one consistent binary label.
    label_counts = df.groupby("participant_id")[TARGET].nunique()
    inconsistent = label_counts[label_counts > 1]

    if not inconsistent.empty:
        raise ValueError(
            f"Inconsistent labels for participants: "
            f"{inconsistent.index.tolist()}"
        )

    # Aggregate windows into one row per participant.
    # Mean window features summarize the session; the median
    # valid-frame ratio provides a robust quality summary.
    aggregation = {
        col: "mean" for col in FEATURE_COLUMNS
    }
    aggregation["valid_frame_ratio"] = "median"
    aggregation[TARGET] = "first"

    participants = (
        df.groupby("participant_id")
        .agg(aggregation)
        .reset_index()
    )

    return participants


def main():
    train = load_participant_table("train")
    dev = load_participant_table("development")

    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET].astype(int)

    X_dev = dev[FEATURE_COLUMNS]
    y_dev = dev[TARGET].astype(int)

    if y_train.nunique() != 2:
        raise ValueError("Training data must contain both classes.")

    if y_dev.nunique() != 2:
        raise ValueError("Development data must contain both classes.")

    # Fit imputation, scaling, and classification on training data only.
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )),
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_dev)
    probabilities = model.predict_proba(X_dev)[:, 1]

    metrics = {
        "task": "PHQ8_Binary prediction from gaze and head-pose features",
        "model": "Median imputation + StandardScaler + LogisticRegression",
        "train_participants": int(len(train)),
        "development_participants": int(len(dev)),
        "feature_count": len(FEATURE_COLUMNS),
        "accuracy": float(accuracy_score(y_dev, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_dev, predictions)
        ),
        "f1_class_1": float(
            f1_score(y_dev, predictions, zero_division=0)
        ),
        "auroc": float(roc_auc_score(y_dev, probabilities)),
        "confusion_matrix_labels_0_1": confusion_matrix(
            y_dev, predictions, labels=[0, 1]
        ).tolist(),
        "development_class_counts": {
            str(int(k)): int(v)
            for k, v in y_dev.value_counts().sort_index().items()
        },
        "note": (
            "Exploratory baseline only. Development set contains "
            "34 participants; results are uncertain and do not "
            "represent clinical diagnostic performance."
        ),
    }

    output_predictions = dev[["participant_id", TARGET]].copy()
    output_predictions["predicted_PHQ8_Binary"] = predictions
    output_predictions["probability_class_1"] = probabilities
    output_predictions.to_csv(
        RESULTS / "gaze_baseline_predictions.csv",
        index=False,
    )

    with (RESULTS / "gaze_baseline_metrics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=2)

    joblib.dump(
        model,
        MODELS / "nova_gaze_baseline.joblib",
    )

    print("\nParticipant-level data")
    print("Training participants:", len(train))
    print("Development participants:", len(dev))
    print("Features:", len(FEATURE_COLUMNS))
    print("\nDevelopment metrics")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report")
    print(classification_report(
        y_dev,
        predictions,
        labels=[0, 1],
        zero_division=0,
    ))
    print("\nSaved model:", MODELS / "nova_gaze_baseline.joblib")
    print("Saved metrics:", RESULTS / "gaze_baseline_metrics.json")
    print("Saved predictions:", RESULTS / "gaze_baseline_predictions.csv")


if __name__ == "__main__":
    main()

