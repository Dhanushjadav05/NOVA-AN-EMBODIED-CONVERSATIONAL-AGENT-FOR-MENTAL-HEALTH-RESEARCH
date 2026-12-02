"""
Model Architecture, Preprocessing Pipeline, and Training Engine
Implements regularized baselines (Logistic Regression, Support Vector Machine,
Random Forest, Gradient Boosting) and a deep neural network for clinical depression classification.
Strictly fits preprocessing on training data and handles class imbalance.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    MODELS_DIR,
    BASELINE_MODELS_DIR,
    RANDOM_SEED
)

logger = logging.getLogger("FacialPipeline.Models")


class PreprocessingPipeline:
    """
    Guarantees strict leakage prevention by fitting imputation, scaling,
    and feature selection ONLY on the training split.
    """
    def __init__(self, k_features: int = 35):
        self.k_features = k_features
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.feature_selector = SelectKBest(score_func=f_classif, k=k_features)
        self.selected_feature_indices = None
        self.selected_feature_names = None

    def fit(self, X: pd.DataFrame, y: np.ndarray, feature_names: List[str]) -> "PreprocessingPipeline":
        X_imp = self.imputer.fit_transform(X)
        X_scale = self.scaler.fit_transform(X_imp)

        # Cap k_features if dataset has fewer samples
        actual_k = min(self.k_features, X.shape[1], max(10, X.shape[0] - 2))
        self.feature_selector.k = actual_k
        self.feature_selector.fit(X_scale, y)

        self.fit_feature_names = list(feature_names)
        self.selected_feature_indices = self.feature_selector.get_support(indices=True)
        self.selected_feature_names = [feature_names[i] for i in self.selected_feature_indices]
        logger.info(f"Preprocessing fitted: selected {len(self.selected_feature_names)} top facial biomarkers.")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if isinstance(X, pd.DataFrame) and hasattr(self, "fit_feature_names"):
            aligned_data = {
                col: (X[col].values if col in X.columns else np.full(len(X), np.nan))
                for col in self.fit_feature_names
            }
            X_to_impute = pd.DataFrame(aligned_data, index=X.index)
        else:
            X_to_impute = X

        X_imp = self.imputer.transform(X_to_impute)
        X_scale = self.scaler.transform(X_imp)
        return self.feature_selector.transform(X_scale)

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray, feature_names: List[str]) -> np.ndarray:
        return self.fit(X, y, feature_names).transform(X)

    def save(self, output_path: Union[str, Path]):
        joblib.dump(self, output_path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PreprocessingPipeline":
        return joblib.load(path)


class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """
    Lightweight PyTorch neural network wrapper compliant with scikit-learn API.
    """
    def __init__(self, input_dim: int = 35, hidden_dim: int = 64, dropout: float = 0.3, lr: float = 1e-3, epochs: int = 60):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.model = None

    def _build_model(self, in_features: int):
        return nn.Sequential(
            nn.Linear(in_features, self.hidden_dim),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.BatchNorm1d(self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim // 2, 2)
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PyTorchMLPClassifier":
        torch.manual_seed(RANDOM_SEED)
        self.model = self._build_model(X.shape[1])
        self.classes_ = np.unique(y)

        # Compute positive class weight for imbalanced loss
        n_pos = np.sum(y == 1)
        n_neg = np.sum(y == 0)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, float(pos_weight.item())]))

        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=min(16, len(X)), shuffle=True)

        self.model.train()
        for epoch in range(self.epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            logits = self.model(X_t)
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


def get_candidate_models() -> Dict[str, Any]:
    """
    Returns baseline models configured to handle clinical class imbalance.
    """
    return {
        "LogisticRegression": LogisticRegression(
            C=0.5,
            penalty="l2",
            class_weight="balanced",
            random_state=RANDOM_SEED,
            max_iter=1000
        ),
        "SupportVectorMachine": SVC(
            C=1.0,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            max_depth=5,
            min_samples_split=3,
            class_weight="balanced",
            random_state=RANDOM_SEED
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_SEED
        ),
        "NeuralNetwork": PyTorchMLPClassifier(
            hidden_dim=64,
            dropout=0.35,
            lr=1e-3,
            epochs=70
        )
    }


def train_and_tune_models(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_dev_df: pd.DataFrame,
    y_dev: np.ndarray,
    feature_names: List[str]
) -> Dict[str, Any]:
    """
    Trains all candidate models, evaluates on the held-out development set,
    and returns model performance comparisons and the best-performing model.
    """
    logger.info("Initializing Preprocessing Pipeline on training data...")
    preprocessor = PreprocessingPipeline(k_features=min(35, len(feature_names)))
    X_train = preprocessor.fit_transform(X_train_df, y_train, feature_names)
    X_dev = preprocessor.transform(X_dev_df)

    candidates = get_candidate_models()
    model_results = {}
    best_f1 = -1.0
    best_name = None
    best_model = None

    logger.info(f"Training and validating {len(candidates)} model architectures...")

    for name, clf in candidates.items():
        try:
            clf.fit(X_train, y_train)
            dev_preds = clf.predict(X_dev)
            dev_probs = clf.predict_proba(X_dev)[:, 1] if hasattr(clf, "predict_proba") else None

            f1 = float(f1_score(y_dev, dev_preds, pos_label=1, zero_division=0))
            bal_acc = float(balanced_accuracy_score(y_dev, dev_preds))
            try:
                auc = float(roc_auc_score(y_dev, dev_probs)) if dev_probs is not None and len(np.unique(y_dev)) > 1 else 0.5
            except Exception:
                auc = 0.5

            model_results[name] = {
                "f1_score": f1,
                "balanced_accuracy": bal_acc,
                "roc_auc": auc,
                "model": clf,
                "dev_preds": dev_preds,
                "dev_probs": dev_probs
            }

            logger.info(
                f"Model [{name}]: Dev F1={f1:.3f}, Balanced Acc={bal_acc:.3f}, ROC-AUC={auc:.3f}"
            )

            # Check if this is current best
            score_to_maximize = f1 if f1 > 0 else bal_acc
            if score_to_maximize > best_f1:
                best_f1 = score_to_maximize
                best_name = name
                best_model = clf

            # Save candidate checkpoint
            candidate_path = BASELINE_MODELS_DIR / f"{name.lower()}_model.joblib"
            joblib.dump(clf, candidate_path)

        except Exception as e:
            logger.error(f"Error training model {name}: {e}")

    logger.info(f"Selected Best Architecture: {best_name} (Dev Score={best_f1:.3f})")

    # Save best model artifacts
    best_model_path = MODELS_DIR / "best_model.joblib"
    scaler_path = MODELS_DIR / "scaler.joblib"

    joblib.dump(best_model, best_model_path)
    preprocessor.save(scaler_path)

    metadata = {
        "best_model_architecture": best_name,
        "selected_features": preprocessor.selected_feature_names,
        "num_features_used": len(preprocessor.selected_feature_names),
        "validation_f1": best_f1,
        "validation_metrics": {k: {"f1": v["f1_score"], "bal_acc": v["balanced_accuracy"], "auc": v["roc_auc"]} for k, v in model_results.items()}
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "best_model_name": best_name,
        "best_model": best_model,
        "preprocessor": preprocessor,
        "model_results": model_results,
        "metadata": metadata
    }
