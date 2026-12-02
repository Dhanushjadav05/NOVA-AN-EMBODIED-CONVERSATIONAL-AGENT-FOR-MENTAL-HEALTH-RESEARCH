from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, confusion_matrix
)

ROOT = Path(".")
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

FEATURES = [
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

def load_participants(path):
    df = pd.read_csv(path)

    required = ["participant_id", "PHQ8_Binary"] + FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    df = df[required].copy()

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # One row per participant. No participant contributes multiple
    # independent rows to model training or development evaluation.
    grouped = df.groupby("participant_id", as_index=False).agg(
        {**{c: "mean" for c in FEATURES}, "PHQ8_Binary": "first"}
    )

    label_counts = df.groupby("participant_id")["PHQ8_Binary"].nunique()
    if (label_counts > 1).any():
        raise ValueError("Some participants have inconsistent labels.")

    grouped["PHQ8_Binary"] = grouped["PHQ8_Binary"].astype(int)
    return grouped

train = load_participants("data/features/gaze_windows_train.csv")
dev = load_participants("data/features/gaze_windows_development.csv")

X_train = train[FEATURES]
y_train = train["PHQ8_Binary"]
X_dev = dev[FEATURES]
y_dev = dev["PHQ8_Binary"]

print(f"Training participants: {len(train)}")
print(f"Development participants: {len(dev)}")
print("Training class counts:", y_train.value_counts().sort_index().to_dict())
print("Development class counts:", y_dev.value_counts().sort_index().to_dict())

models = {
    "LogisticRegression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced", max_iter=3000, random_state=42
        )),
    ]),
    "SVM_RBF": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf", C=1.0, probability=True,
            class_weight="balanced", random_state=42
        )),
    ]),
    "RandomForest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=500, min_samples_leaf=3,
            class_weight="balanced", random_state=42
        )),
    ]),
    "ExtraTrees": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesClassifier(
            n_estimators=500, min_samples_leaf=3,
            class_weight="balanced", random_state=42
        )),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

for name, pipeline in models.items():
    print(f"\nTesting {name}...")

    # Cross-validated probabilities are generated using training
    # participants only. Each participant is held out from its fold.
    cv_prob = cross_val_predict(
        clone(pipeline), X_train, y_train,
        cv=cv, method="predict_proba"
    )[:, 1]
    cv_pred = (cv_prob >= 0.5).astype(int)

    pipeline.fit(X_train, y_train)
    dev_prob = pipeline.predict_proba(X_dev)[:, 1]
    dev_pred = (dev_prob >= 0.5).astype(int)

    row = {
        "model": name,
        "cv_accuracy": float(accuracy_score(y_train, cv_pred)),
        "cv_balanced_accuracy": float(
            balanced_accuracy_score(y_train, cv_pred)
        ),
        "cv_f1_class1": float(f1_score(y_train, cv_pred, zero_division=0)),
        "cv_auroc": float(roc_auc_score(y_train, cv_prob)),
        "dev_accuracy": float(accuracy_score(y_dev, dev_pred)),
        "dev_balanced_accuracy": float(
            balanced_accuracy_score(y_dev, dev_pred)
        ),
        "dev_f1_class1": float(f1_score(y_dev, dev_pred, zero_division=0)),
        "dev_auroc": float(roc_auc_score(y_dev, dev_prob)),
        "dev_confusion_matrix": confusion_matrix(
            y_dev, dev_pred, labels=[0, 1]
        ).tolist(),
    }
    results.append(row)

    joblib.dump(pipeline, MODELS / f"nova_gaze_{name.lower()}.joblib")

    pd.DataFrame({
        "participant_id": dev["participant_id"],
        "PHQ8_Binary": y_dev,
        "predicted_PHQ8_Binary": dev_pred,
        "probability_class_1": dev_prob,
    }).to_csv(
        RESULTS / f"gaze_{name.lower()}_predictions.csv",
        index=False
    )

    print(json.dumps(row, indent=2))

results_df = pd.DataFrame(results).sort_values(
    "cv_balanced_accuracy", ascending=False
)
results_df.to_csv(RESULTS / "gaze_model_comparison.csv", index=False)

with open(RESULTS / "gaze_model_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n=== MODEL COMPARISON ===")
print(results_df.to_string(index=False))
print("\nSaved comparison to results/gaze_model_comparison.csv")
print("Saved new models to models/")
print(
    "\nResearch baseline only: do not interpret these outputs "
    "as clinical diagnoses."
)
