"""
Evaluation, Scientific Validity, and Visualization Engine
Computes clinical classification metrics on Held-Out Development and Test Splits,
generates publication-ready plots (Confusion Matrix, ROC Curve, Feature Importance),
and exports comprehensive scientific audit reports.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)

from src.config import RESULTS_DIR, TARGET_BINARY

logger = logging.getLogger("FacialPipeline.Evaluate")


def _compute_split_metrics(
    model: Any,
    preprocessor: Any,
    X_df: pd.DataFrame,
    y_true: np.ndarray,
    pids: np.ndarray,
    split_name: str = "dev"
) -> Tuple[Dict[str, Any], pd.DataFrame, np.ndarray, Optional[np.ndarray]]:
    """Helper to compute full classification metrics on a single evaluation split."""
    X_proc = preprocessor.transform(X_df)
    preds = model.predict(X_proc)
    probs = model.predict_proba(X_proc)[:, 1] if hasattr(model, "predict_proba") else None

    acc = float(accuracy_score(y_true, preds))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    prec = float(precision_score(y_true, preds, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))

    try:
        auc = float(roc_auc_score(y_true, probs)) if probs is not None and len(np.unique(y_true)) > 1 else 0.5
    except Exception:
        auc = 0.5

    cm = confusion_matrix(y_true, preds)
    tn = int(cm[0, 0]) if cm.shape == (2, 2) else int(cm[0, 0])
    fp = int(cm[0, 1]) if cm.shape == (2, 2) else 0
    fn = int(cm[1, 0]) if cm.shape == (2, 2) else 0
    tp = int(cm[1, 1]) if cm.shape == (2, 2) else 0
    spec = float(tn / max(tn + fp, 1))

    metrics = {
        "sample_count": int(len(y_true)),
        "class_distribution": {
            "control_n": int(np.sum(y_true == 0)),
            "depressed_n": int(np.sum(y_true == 1))
        },
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": prec,
        "recall_sensitivity": rec,
        "specificity": spec,
        "f1_score": f1,
        "roc_auc": auc,
        "confusion_matrix": {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp
        }
    }

    pred_df = pd.DataFrame({
        "Participant_ID": pids,
        "Split": split_name,
        "GroundTruth_Binary": y_true,
        "Predicted_Binary": preds,
        "Predicted_Depression_Prob": probs if probs is not None else [float(p) for p in preds],
        "Correct": (y_true == preds)
    })

    return metrics, pred_df, cm, probs


def evaluate_model_performance(
    model: Any,
    preprocessor: Any,
    X_dev_df: pd.DataFrame,
    y_dev: np.ndarray,
    dev_pids: np.ndarray,
    model_name: str = "BestModel",
    X_test_df: Optional[pd.DataFrame] = None,
    y_test: Optional[np.ndarray] = None,
    test_pids: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Evaluates model on held-out development participants (and official test split if provided)
    and produces complete metrics, plots, and predictions.
    """
    dev_metrics, dev_pred_df, dev_cm, dev_probs = _compute_split_metrics(
        model, preprocessor, X_dev_df, y_dev, dev_pids, split_name="dev"
    )

    metrics = {
        "model_architecture": model_name,
        **dev_metrics,
        "validation_split": dev_metrics
    }

    all_preds_dfs = [dev_pred_df]

    if X_test_df is not None and not X_test_df.empty and y_test is not None and len(y_test) > 0:
        test_metrics, test_pred_df, test_cm, test_probs = _compute_split_metrics(
            model, preprocessor, X_test_df, y_test, test_pids, split_name="test"
        )
        metrics["test_split"] = test_metrics
        all_preds_dfs.append(test_pred_df)
        logger.info(
            f"Held-Out Official Test Split (N={len(y_test)}): "
            f"Acc={test_metrics['accuracy']:.1%}, BalAcc={test_metrics['balanced_accuracy']:.1%}, "
            f"F1={test_metrics['f1_score']:.3f}, ROC-AUC={test_metrics['roc_auc']:.3f}"
        )

    # Save detailed participant predictions
    combined_pred_df = pd.concat(all_preds_dfs, ignore_index=True)
    pred_path = RESULTS_DIR / "participant_predictions.csv"
    combined_pred_df.to_csv(pred_path, index=False)
    logger.info(f"Saved participant-level predictions ({len(combined_pred_df)} records) to {pred_path}")

    # Save evaluation report JSON
    report_path = RESULTS_DIR / "evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved evaluation metrics to {report_path}")

    # Generate Plots
    generate_evaluation_plots(dev_cm, y_dev, dev_probs, model, preprocessor)

    return metrics


def generate_evaluation_plots(
    cm: np.ndarray,
    y_true: np.ndarray,
    y_probs: Optional[np.ndarray],
    model: Any,
    preprocessor: Any
):
    """
    Generates and saves publication-quality visualization figures.
    """
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.85)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center", fontsize=16, fontweight="bold",
                    color="white" if val > cm.max() / 2 else "black")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Control (PHQ<10)", "Depressed (PHQ>=10)"], fontsize=11)
    ax.set_yticklabels(["Control (PHQ<10)", "Depressed (PHQ>=10)"], fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=12, labelpad=10)
    ax.set_ylabel("True Ground Truth", fontsize=12, labelpad=10)
    ax.set_title("Confusion Matrix (Validation Split)", fontsize=14, pad=15)
    plt.tight_layout()
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    logger.info(f"Saved confusion matrix plot to {cm_path}")

    # 2. ROC Curve
    if y_probs is not None and len(np.unique(y_true)) > 1:
        try:
            fpr, tpr, _ = roc_curve(y_true, y_probs)
            auc_val = roc_auc_score(y_true, y_probs)

            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(fpr, tpr, color="#2b5c8f", lw=2.5, label=f"ROC Curve (AUC = {auc_val:.3f})")
            ax.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Random Chance")
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
            ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
            ax.set_title("Receiver Operating Characteristic (ROC)", fontsize=14)
            ax.legend(loc="lower right", frameon=True)
            plt.tight_layout()
            roc_path = RESULTS_DIR / "roc_curve.png"
            plt.savefig(roc_path, dpi=300)
            plt.close()
            logger.info(f"Saved ROC curve to {roc_path}")
        except Exception as e:
            logger.warning(f"Could not generate ROC curve: {e}")

    # 3. Top Feature Importance / Coefficients
    try:
        feat_names = preprocessor.selected_feature_names
        importances = None

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        elif hasattr(preprocessor, "feature_selector") and hasattr(preprocessor.feature_selector, "scores_"):
            all_scores = preprocessor.feature_selector.scores_
            importances = np.array([all_scores[i] for i in preprocessor.selected_feature_indices])

        if importances is not None and len(importances) == len(feat_names):
            top_k = min(15, len(feat_names))
            top_indices = np.argsort(importances)[-top_k:]

            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(range(top_k), importances[top_indices], color="#3a86c8", align="center")
            ax.set_yticks(range(top_k))
            ax.set_yticklabels([feat_names[i] for i in top_indices], fontsize=10)
            ax.set_xlabel("Relative Importance / Magnitude", fontsize=12)
            ax.set_title(f"Top {top_k} Facial Behavioral Predictors", fontsize=14)
            plt.tight_layout()
            feat_path = RESULTS_DIR / "feature_importance.png"
            plt.savefig(feat_path, dpi=300)
            plt.close()
            logger.info(f"Saved feature importance plot to {feat_path}")
    except Exception as e:
        logger.warning(f"Could not generate feature importance plot: {e}")


def write_pipeline_summary_report(
    eval_metrics: Dict[str, Any],
    dataset_info: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None
) -> Path:
    """
    Generates a scientific Markdown summary report for research dissemination.
    """
    if output_path is None:
        output_path = RESULTS_DIR / "pipeline_summary.md"
    output_path = Path(output_path)

    test_section = ""
    test_row = ""
    if "test_split" in eval_metrics:
        ts = eval_metrics["test_split"]
        test_row = (
            f"| **Official Test Set** | {ts['sample_count']} | "
            f"{ts['class_distribution']['control_n']} | {ts['class_distribution']['depressed_n']} |\n"
        )
        test_section = f"""
## 5. Official Held-Out Test Split Performance (N={ts['sample_count']})
- **Test Accuracy:** {ts.get('accuracy', 0.0):.1%}
- **Test Balanced Accuracy:** {ts.get('balanced_accuracy', 0.0):.1%}
- **Test Sensitivity / Recall:** {ts.get('recall_sensitivity', 0.0):.1%}
- **Test Specificity:** {ts.get('specificity', 0.0):.1%}
- **Test Precision:** {ts.get('precision', 0.0):.1%}
- **Test F1-Score:** {ts.get('f1_score', 0.0):.3f}
- **Test ROC-AUC:** {ts.get('roc_auc', 0.0):.3f}
- **Confusion Matrix (TN / FP / FN / TP):** {ts['confusion_matrix']['true_negatives']} / {ts['confusion_matrix']['false_positives']} / {ts['confusion_matrix']['false_negatives']} / {ts['confusion_matrix']['true_positives']}
"""

    report_content = f"""# Facial Expression & Behavior ML Pipeline: Scientific Report

## 1. Executive Summary
- **Research Goal:** Automated facial expression, action unit, and behavioral feature extraction for depression risk estimation in multimodal mental health research.
- **Dataset:** DAIC-WOZ Clinical Depression Database (AVEC 2017 Challenge - Complete 189 Participant Cohort).
- **Target Variable:** PHQ-8 Binary Depression (`PHQ-8 >= 10`, DSM-5 aligned moderate-to-severe depression).
- **Best Model Architecture:** {eval_metrics.get('model_architecture', 'N/A')}
- **Validation Balanced Accuracy:** {eval_metrics.get('balanced_accuracy', 0.0):.1%}
- **Validation F1-Score:** {eval_metrics.get('f1_score', 0.0):.3f}
- **Validation ROC-AUC:** {eval_metrics.get('roc_auc', 0.0):.3f}

## 2. Participant Cohort and Splits
| Partition | Total Participants | Control (PHQ < 10) | Depressed (PHQ >= 10) |
| :--- | :--- | :--- | :--- |
| **Training Set** | {dataset_info.get('train_total', 'N/A')} | {dataset_info.get('train_control', 'N/A')} | {dataset_info.get('train_depressed', 'N/A')} |
| **Development Set** | {dataset_info.get('dev_total', 'N/A')} | {eval_metrics['class_distribution']['control_n']} | {eval_metrics['class_distribution']['depressed_n']} |
{test_row}| **Total Cohort** | {dataset_info.get('total_participants', 'N/A')} | - | - |

> [!NOTE]
> All participant splits strictly honor the official AVEC 2017 partition to eliminate any possibility of participant or temporal leakage between training, validation, and testing.

## 3. Extracted Facial Behavioral Features
1. **Facial Action Units (FACS):**
   - Positive affect: AU12 (Lip corner puller / smile), AU06 (Cheek raiser / Duchenne smile).
   - Negative affect & distress: AU15 (Lip corner depressor / frown), AU04 (Brow lowerer / furrow).
   - Emotional expressivity: Overall AU variance, velocity std, and flat affect index.
2. **Head Kinematics & Posture:**
   - Downward head tilt angle (`Rx` pitch).
   - Head velocity and psychomotor stillness ratio.
3. **Oculomotor & Gaze Dynamics:**
   - Downward gaze direction ratio (`gaze_y`).
   - Gaze aversion from conversational center.
   - Spontaneous blink rate per minute (AU45).

## 4. Held-Out Development Split Performance (N={dataset_info.get('dev_total', 'N/A')})
- **Accuracy:** {eval_metrics.get('accuracy', 0.0):.1%}
- **Balanced Accuracy:** {eval_metrics.get('balanced_accuracy', 0.0):.1%}
- **Sensitivity / Recall:** {eval_metrics.get('recall_sensitivity', 0.0):.1%}
- **Specificity:** {eval_metrics.get('specificity', 0.0):.1%}
- **Precision:** {eval_metrics.get('precision', 0.0):.1%}
- **F1-Score:** {eval_metrics.get('f1_score', 0.0):.3f}
- **ROC-AUC:** {eval_metrics.get('roc_auc', 0.0):.3f}

### Validation Confusion Matrix
- True Negatives: {eval_metrics['confusion_matrix']['true_negatives']}
- False Positives: {eval_metrics['confusion_matrix']['false_positives']}
- False Negatives: {eval_metrics['confusion_matrix']['false_negatives']}
- True Positives: {eval_metrics['confusion_matrix']['true_positives']}
{test_section}
## 6. Scientific Limitations & Ethical Validity
1. **Target Specificity:** This model is trained specifically on PHQ-8 self-report depression scores. Predictions reflect potential depressive symptom severity and **must not** be conflated with PTSD, generalized anxiety disorder, or other psychological distress conditions without independent clinical validation.
2. **Avatar Integration:** The feature extractor module outputs standard ARKit blendshape names (`browDown`, `mouthSmile`, `jawOpen`, `eyeBlink`) for direct compatibility with Unity SkinnedMeshRenderer avatars.
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    logger.info(f"Saved scientific pipeline summary report to {output_path}")
    return output_path
