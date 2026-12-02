
from pathlib import Path
import json

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

TARGET = "PHQ8_Binary"


def load_participants(split):
    df = pd.read_csv(FEATURES / f"gaze_windows_{split}.csv")

    # One label per participant; validate consistency.
    counts = df.groupby("participant_id")[TARGET].nunique()
    if (counts > 1).any():
        raise ValueError(f"Inconsistent labels in {split} split")

    return (
        df.groupby("participant_id")[TARGET]
        .first()
        .dropna()
        .astype(int)
        .reset_index()
    )


def main():
    train = load_participants("train")
    dev = load_participants("development")

    overlap = set(train["participant_id"]) & set(dev["participant_id"])
    if overlap:
        raise ValueError(f"Participant overlap: {sorted(overlap)}")

    y_train = train[TARGET]
    y_dev = dev[TARGET]

    model = DummyClassifier(strategy="most_frequent")
    model.fit(train[["participant_id"]], y_train)

    predictions = model.predict(dev[["participant_id"]])
    probabilities = model.predict_proba(dev[["participant_id"]])[:, 1]

    metrics = {
        "model": "Majority-class DummyClassifier",
        "train_participants": len(train),
        "development_participants": len(dev),
        "accuracy": float(accuracy_score(y_dev, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_dev, predictions)
        ),
        "f1_class_1": float(
            f1_score(y_dev, predictions, zero_division=0)
        ),
        "auroc": (
            float(roc_auc_score(y_dev, probabilities))
            if y_dev.nunique() == 2 else None
        ),
        "note": (
            "Reference baseline only. This model always predicts "
            "the majority training class and does not use gaze features."
        ),
    }

    output = RESULTS / "gaze_dummy_baseline_metrics.json"
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
