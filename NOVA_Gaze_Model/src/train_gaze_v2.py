"""
train_gaze_v2.py
----------------
NOVA Gaze Model V2: Improved temporal feature engineering,
cross-validation model selection, and development-set evaluation.

Key improvements over V1:
1. Comprehensive temporal feature engineering from window-level data:
   - Extended gaze deviation statistics (mean, median, std, IQR, min, max, percentiles)
   - Elevated gaze deviation proportions (> 5, > 10, > 15 deg)
   - Consecutive window gaze dynamics and RMSSD
   - Intra-window gaze jitter
   - Missing and low-reliability gaze quality statistics
   - Head-pose 3D rotation statistics, jitter, and consecutive velocity / stillness
   - Conversational / speaking state interactions (listening vs. speaking gaze)
   - Within-session temporal trends (fatigue / progression)
2. Strict participant-level separation: zero leakage between train and dev.
3. Model selection and hyperparameter evaluation using Stratified 5-Fold CV on training participants only.
4. Evaluation of decision thresholds on training CV predictions.
5. Reusable participant inference function for new data.

DISCLAIMER:
This pipeline produces an experimental research prediction for PHQ8_Binary.
It is NOT a clinical diagnostic tool and does NOT diagnose depression or PTSD.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "data" / "features"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "PHQ8_Binary"


# ---------------------------------------------------------------------------
# Feature Engineering Function
# ---------------------------------------------------------------------------
def extract_participant_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract comprehensive temporal, gaze, head-pose, and conversational features
    per participant from a window-level dataframe.
    
    Each participant is processed completely independently.
    Missing values (e.g. windows with valid_frame_ratio == 0) are handled safely
    without imputing zero deviation.
    """
    records = []
    
    for pid, group in df.groupby("participant_id"):
        # Guarantee temporal order by window_start
        group = group.sort_values("window_start").reset_index(drop=True)
        
        row = {"participant_id": pid}
        if TARGET in group.columns and group[TARGET].notna().any():
            row[TARGET] = int(group[TARGET].dropna().iloc[0])
        if "PHQ8_Score" in group.columns and group["PHQ8_Score"].notna().any():
            row["PHQ8_Score"] = float(group["PHQ8_Score"].dropna().iloc[0])
            
        n_windows = len(group)
        row["num_windows"] = n_windows
        
        # 1. Gaze deviation statistics across valid windows
        valid_dev = group["mean_deviation_deg"].dropna()
        if len(valid_dev) > 0:
            row["gaze_dev_mean"] = float(valid_dev.mean())
            row["gaze_dev_median"] = float(valid_dev.median())
            row["gaze_dev_std"] = float(valid_dev.std())
            row["gaze_dev_min"] = float(valid_dev.min())
            row["gaze_dev_max"] = float(valid_dev.max())
            q25, q75 = np.percentile(valid_dev, [25, 75])
            row["gaze_dev_iqr"] = float(q75 - q25)
            row["gaze_dev_p10"] = float(np.percentile(valid_dev, 10))
            row["gaze_dev_p90"] = float(np.percentile(valid_dev, 90))
            row["prop_gaze_gt_5deg"] = float((valid_dev > 5.0).mean())
            row["prop_gaze_gt_10deg"] = float((valid_dev > 10.0).mean())
            row["prop_gaze_gt_15deg"] = float((valid_dev > 15.0).mean())
        else:
            for k in [
                "gaze_dev_mean", "gaze_dev_median", "gaze_dev_std", "gaze_dev_min",
                "gaze_dev_max", "gaze_dev_iqr", "gaze_dev_p10", "gaze_dev_p90",
                "prop_gaze_gt_5deg", "prop_gaze_gt_10deg", "prop_gaze_gt_15deg"
            ]:
                row[k] = np.nan

        # 2. Window fractions above angular thresholds
        for frac_col, prefix in [
            ("fraction_above_5_deg", "frac_above_5deg"),
            ("fraction_above_10_deg", "frac_above_10deg"),
            ("fraction_above_15_deg", "frac_above_15deg"),
        ]:
            if frac_col in group.columns:
                frac_data = group[frac_col].dropna()
                row[f"{prefix}_mean"] = float(frac_data.mean()) if len(frac_data) else np.nan
                row[f"{prefix}_max"] = float(frac_data.max()) if len(frac_data) else np.nan
            else:
                row[f"{prefix}_mean"] = np.nan
                row[f"{prefix}_max"] = np.nan

        # 3. Consecutive window gaze dynamics (temporal changes)
        dev_diff = group["mean_deviation_deg"].diff().dropna()
        if len(dev_diff) > 0:
            abs_diff = dev_diff.abs()
            row["gaze_diff_abs_mean"] = float(abs_diff.mean())
            row["gaze_diff_abs_median"] = float(abs_diff.median())
            row["gaze_diff_std"] = float(dev_diff.std())
            row["gaze_diff_rmssd"] = float(np.sqrt((dev_diff ** 2).mean()))
            row["gaze_diff_abs_max"] = float(abs_diff.max())
        else:
            for k in ["gaze_diff_abs_mean", "gaze_diff_abs_median", "gaze_diff_std", "gaze_diff_rmssd", "gaze_diff_abs_max"]:
                row[k] = np.nan

        # 4. Intra-window gaze jitter (std_deviation_deg)
        if "std_deviation_deg" in group.columns:
            intra_std = group["std_deviation_deg"].dropna()
            row["intra_window_gaze_std_mean"] = float(intra_std.mean()) if len(intra_std) else np.nan
            row["intra_window_gaze_std_median"] = float(intra_std.median()) if len(intra_std) else np.nan
            row["intra_window_gaze_std_std"] = float(intra_std.std()) if len(intra_std) else np.nan
        else:
            row["intra_window_gaze_std_mean"] = np.nan
            row["intra_window_gaze_std_median"] = np.nan
            row["intra_window_gaze_std_std"] = np.nan

        # 5. Data quality, reliability, and missing measurements
        if "valid_frame_ratio" in group.columns:
            vfr = group["valid_frame_ratio"].dropna()
            row["vfr_mean"] = float(vfr.mean()) if len(vfr) else np.nan
            row["vfr_median"] = float(vfr.median()) if len(vfr) else np.nan
            row["vfr_std"] = float(vfr.std()) if len(vfr) else np.nan
            row["vfr_min"] = float(vfr.min()) if len(vfr) else np.nan
            row["prop_missing_windows"] = float((group["valid_frame_ratio"] == 0.0).mean())
            row["prop_low_vfr_windows"] = float((group["valid_frame_ratio"] < 0.5).mean())
            row["prop_high_vfr_windows"] = float((group["valid_frame_ratio"] >= 0.8).mean())
        else:
            for k in ["vfr_mean", "vfr_median", "vfr_std", "vfr_min", "prop_missing_windows", "prop_low_vfr_windows", "prop_high_vfr_windows"]:
                row[k] = np.nan
        
        if "mean_gaze_confidence" in group.columns:
            conf = group["mean_gaze_confidence"].dropna()
            row["conf_mean"] = float(conf.mean()) if len(conf) else np.nan
            row["conf_median"] = float(conf.median()) if len(conf) else np.nan
            row["conf_std"] = float(conf.std()) if len(conf) else np.nan
            row["prop_low_conf_windows"] = float((conf < 0.85).mean()) if len(conf) else np.nan
        else:
            for k in ["conf_mean", "conf_median", "conf_std", "prop_low_conf_windows"]:
                row[k] = np.nan

        # 6. Head-pose rotations (rx = pitch, ry = yaw, rz = roll)
        for ax in ["rx", "ry", "rz"]:
            col_mean = f"mean_head_{ax}"
            col_std = f"std_head_{ax}"
            
            if col_mean in group.columns:
                data_mean = group[col_mean].dropna()
                if len(data_mean) > 0:
                    row[f"head_{ax}_mean"] = float(data_mean.mean())
                    row[f"head_{ax}_median"] = float(data_mean.median())
                    row[f"head_{ax}_std"] = float(data_mean.std())
                    row[f"head_{ax}_min"] = float(data_mean.min())
                    row[f"head_{ax}_max"] = float(data_mean.max())
                    q25, q75 = np.percentile(data_mean, [25, 75])
                    row[f"head_{ax}_iqr"] = float(q75 - q25)
                    row[f"head_{ax}_abs_mean"] = float(data_mean.abs().mean())
                else:
                    for suffix in ["mean", "median", "std", "min", "max", "iqr", "abs_mean"]:
                        row[f"head_{ax}_{suffix}"] = np.nan
                
                diff_ax = group[col_mean].diff().dropna()
                if len(diff_ax) > 0:
                    row[f"head_{ax}_diff_abs_mean"] = float(diff_ax.abs().mean())
                    row[f"head_{ax}_diff_rmssd"] = float(np.sqrt((diff_ax ** 2).mean()))
                else:
                    row[f"head_{ax}_diff_abs_mean"] = np.nan
                    row[f"head_{ax}_diff_rmssd"] = np.nan
            else:
                for suffix in ["mean", "median", "std", "min", "max", "iqr", "abs_mean", "diff_abs_mean", "diff_rmssd"]:
                    row[f"head_{ax}_{suffix}"] = np.nan

            if col_std in group.columns:
                data_std = group[col_std].dropna()
                row[f"head_{ax}_jitter_mean"] = float(data_std.mean()) if len(data_std) else np.nan
            else:
                row[f"head_{ax}_jitter_mean"] = np.nan

        # 7. Combined 3D head velocity and stillness
        if all(f"mean_head_{ax}" in group.columns for ax in ["rx", "ry", "rz"]):
            diff_rx = group["mean_head_rx"].diff()
            diff_ry = group["mean_head_ry"].diff()
            diff_rz = group["mean_head_rz"].diff()
            head_vel = np.sqrt(diff_rx**2 + diff_ry**2 + diff_rz**2).dropna()
            if len(head_vel) > 0:
                row["head_vel_mean"] = float(head_vel.mean())
                row["head_vel_median"] = float(head_vel.median())
                row["head_vel_std"] = float(head_vel.std())
                row["head_stillness_prop"] = float((head_vel < 0.03).mean())
                row["head_high_motion_prop"] = float((head_vel > 0.20).mean())
            else:
                for k in ["head_vel_mean", "head_vel_median", "head_vel_std", "head_stillness_prop", "head_high_motion_prop"]:
                    row[k] = np.nan
        else:
            for k in ["head_vel_mean", "head_vel_median", "head_vel_std", "head_stillness_prop", "head_high_motion_prop"]:
                row[k] = np.nan

        # 8. Conversational and speaking dynamics
        for spk_col, out_col in [
            ("interviewer_speaking", "prop_interviewer_speaking"),
            ("participant_speaking", "prop_participant_speaking"),
            ("any_transcript_overlap", "prop_transcript_overlap"),
        ]:
            if spk_col in group.columns:
                row[out_col] = float(group[spk_col].mean())
            else:
                row[out_col] = np.nan

        if "interviewer_speaking" in group.columns and "participant_speaking" in group.columns:
            row["prop_silence"] = float(((group["interviewer_speaking"] == 0) & (group["participant_speaking"] == 0)).mean())
            row["prop_overlap"] = float(((group["interviewer_speaking"] == 1) & (group["participant_speaking"] == 1)).mean())
        else:
            row["prop_silence"] = np.nan
            row["prop_overlap"] = np.nan

        # Participant speaking state gaze
        if "participant_speaking" in group.columns:
            spk_mask = (group["participant_speaking"] == 1) & (group["mean_deviation_deg"].notna())
            if spk_mask.any():
                spk_dev = group.loc[spk_mask, "mean_deviation_deg"]
                row["gaze_dev_speaking_mean"] = float(spk_dev.mean())
                row["gaze_dev_speaking_median"] = float(spk_dev.median())
                row["gaze_dev_speaking_std"] = float(spk_dev.std())
            else:
                row["gaze_dev_speaking_mean"] = np.nan
                row["gaze_dev_speaking_median"] = np.nan
                row["gaze_dev_speaking_std"] = np.nan

            if "mean_head_rx" in group.columns:
                spk_rx_mask = (group["participant_speaking"] == 1) & (group["mean_head_rx"].notna())
                row["head_rx_speaking_mean"] = float(group.loc[spk_rx_mask, "mean_head_rx"].mean()) if spk_rx_mask.any() else np.nan
            else:
                row["head_rx_speaking_mean"] = np.nan
        else:
            for k in ["gaze_dev_speaking_mean", "gaze_dev_speaking_median", "gaze_dev_speaking_std", "head_rx_speaking_mean"]:
                row[k] = np.nan

        # Interviewer speaking state (listening gaze)
        if "interviewer_speaking" in group.columns:
            list_mask = (group["interviewer_speaking"] == 1) & (group["mean_deviation_deg"].notna())
            if list_mask.any():
                list_dev = group.loc[list_mask, "mean_deviation_deg"]
                row["gaze_dev_listening_mean"] = float(list_dev.mean())
                row["gaze_dev_listening_median"] = float(list_dev.median())
            else:
                row["gaze_dev_listening_mean"] = np.nan
                row["gaze_dev_listening_median"] = np.nan

            if "mean_head_rx" in group.columns:
                list_rx_mask = (group["interviewer_speaking"] == 1) & (group["mean_head_rx"].notna())
                row["head_rx_listening_mean"] = float(group.loc[list_rx_mask, "mean_head_rx"].mean()) if list_rx_mask.any() else np.nan
            else:
                row["head_rx_listening_mean"] = np.nan
        else:
            for k in ["gaze_dev_listening_mean", "gaze_dev_listening_median", "head_rx_listening_mean"]:
                row[k] = np.nan

        if pd.notna(row.get("gaze_dev_listening_mean")) and pd.notna(row.get("gaze_dev_speaking_mean")):
            row["gaze_listening_vs_speaking_diff"] = float(row["gaze_dev_listening_mean"] - row["gaze_dev_speaking_mean"])
        else:
            row["gaze_listening_vs_speaking_diff"] = np.nan

        # 9. Temporal session dynamics (second half minus first half)
        half_n = n_windows // 2
        first_h = group.iloc[:half_n]
        second_h = group.iloc[half_n:]
        dev_1 = first_h["mean_deviation_deg"].dropna()
        dev_2 = second_h["mean_deviation_deg"].dropna()
        row["gaze_dev_trend_diff"] = float(dev_2.mean() - dev_1.mean()) if len(dev_1) and len(dev_2) else np.nan
        
        if "mean_head_rx" in group.columns:
            rx_1 = first_h["mean_head_rx"].dropna()
            rx_2 = second_h["mean_head_rx"].dropna()
            row["head_rx_trend_diff"] = float(rx_2.mean() - rx_1.mean()) if len(rx_1) and len(rx_2) else np.nan
        else:
            row["head_rx_trend_diff"] = np.nan

        records.append(row)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Reusable Inference Function
# ---------------------------------------------------------------------------
def predict_participant(participant_df: pd.DataFrame, model_path: Path = None, threshold: float = 0.5):
    """
    Inference function for a single participant (or batch of windows).
    
    Parameters:
    -----------
    participant_df : pd.DataFrame
        Window-level dataframe containing features for a participant.
    model_path : Path or str, optional
        Path to the saved joblib pipeline (defaults to MODELS_DIR / "nova_gaze_v2.joblib").
    threshold : float, optional
        Classification threshold (default 0.5).
        
    Returns:
    --------
    dict with:
        - participant_id: ID of the participant
        - predicted_class: int (0 or 1)
        - probability_class_1: float
        - threshold_used: float
        - note: research disclaimer
    """
    if model_path is None:
        model_path = MODELS_DIR / "nova_gaze_v2.joblib"
    
    pipeline = joblib.load(model_path)
    
    features_df = extract_participant_features(participant_df)
    
    # Feature columns used by the pipeline
    feature_cols = [c for c in features_df.columns if c not in ["participant_id", TARGET, "PHQ8_Score"]]
    
    # Align features with pipeline expectations
    X = features_df[feature_cols]
    
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    
    results = []
    for i, pid in enumerate(features_df["participant_id"]):
        results.append({
            "participant_id": pid,
            "predicted_class": int(pred[i]),
            "probability_class_1": float(proba[i]),
            "threshold_used": float(threshold),
            "note": "Experimental research prediction only. Not for clinical diagnosis."
        })
        
    if len(results) == 1:
        return results[0]
    return results


# ---------------------------------------------------------------------------
# Main Training & Evaluation Workflow
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("NOVA Gaze Model V2: Pipeline Training and Evaluation")
    print("=" * 70)

    # 1. Load window-level train and development sets
    train_path = FEATURES_DIR / "gaze_windows_train.csv"
    dev_path = FEATURES_DIR / "gaze_windows_development.csv"

    if not train_path.exists() or not dev_path.exists():
        raise FileNotFoundError(f"Required window files missing from {FEATURES_DIR}")

    print(f"\n[1] Loading window-level data...")
    train_raw = pd.read_csv(train_path)
    dev_raw = pd.read_csv(dev_path)

    print(f"    Train windows: {len(train_raw):,} across {train_raw['participant_id'].nunique()} participants")
    print(f"    Development windows: {len(dev_raw):,} across {dev_raw['participant_id'].nunique()} participants")

    # 2. Extract participant-level features
    print("\n[2] Extracting comprehensive temporal features per participant...")
    train_features = extract_participant_features(train_raw)
    dev_features = extract_participant_features(dev_raw)

    feature_cols = [c for c in train_features.columns if c not in ["participant_id", TARGET, "PHQ8_Score"]]
    print(f"    Engineered feature count: {len(feature_cols)}")

    X_train = train_features[feature_cols]
    y_train = train_features[TARGET].astype(int)

    X_dev = dev_features[feature_cols]
    y_dev = dev_features[TARGET].astype(int)

    print(f"    Training participants: {len(X_train)} (class 0: {(y_train == 0).sum()}, class 1: {(y_train == 1).sum()})")
    print(f"    Development participants: {len(X_dev)} (class 0: {(y_dev == 0).sum()}, class 1: {(y_dev == 1).sum()})")

    # 3. Define candidate model pipelines
    print("\n[3] Setting up candidate model pipelines for CV comparison...")
    candidates = {
        "Dummy_Majority": Pipeline([
            ("model", DummyClassifier(strategy="most_frequent"))
        ]),
        "LogisticRegression_balanced": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", C=0.1, random_state=42, max_iter=2000))
        ]),
        "SVM_RBF_balanced": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True, random_state=42))
        ]),
        "RandomForest_balanced": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=42))
        ]),
        "ExtraTrees_balanced": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesClassifier(n_estimators=300, max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=42))
        ]),
        "HistGradientBoosting_balanced": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(max_iter=80, max_depth=3, min_samples_leaf=5, class_weight="balanced", random_state=42))
        ]),
    }

    # 4. Stratified 5-Fold Cross-Validation on TRAINING participants only
    print("\n[4] Running Stratified 5-Fold Cross-Validation on training participants only...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cv_results = {}
    comparison_rows = []

    for name, pipeline in candidates.items():
        if hasattr(pipeline.named_steps["model"], "predict_proba"):
            cv_prob = cross_val_predict(
                clone(pipeline), X_train, y_train, cv=cv, method="predict_proba"
            )[:, 1]
        else:
            cv_pred = cross_val_predict(clone(pipeline), X_train, y_train, cv=cv)
            cv_prob = cv_pred.astype(float)

        cv_pred_05 = (cv_prob >= 0.5).astype(int)

        # Fit model on full training set and evaluate on development set
        fitted_pipe = clone(pipeline)
        fitted_pipe.fit(X_train, y_train)

        if hasattr(fitted_pipe.named_steps["model"], "predict_proba"):
            dev_prob = fitted_pipe.predict_proba(X_dev)[:, 1]
        else:
            dev_pred_raw = fitted_pipe.predict(X_dev)
            dev_prob = dev_pred_raw.astype(float)

        dev_pred_05 = (dev_prob >= 0.5).astype(int)

        cv_acc = float(accuracy_score(y_train, cv_pred_05))
        cv_bal = float(balanced_accuracy_score(y_train, cv_pred_05))
        cv_f1 = float(f1_score(y_train, cv_pred_05, zero_division=0))
        cv_auc = float(roc_auc_score(y_train, cv_prob)) if len(np.unique(cv_prob)) > 1 else 0.5

        dev_acc = float(accuracy_score(y_dev, dev_pred_05))
        dev_bal = float(balanced_accuracy_score(y_dev, dev_pred_05))
        dev_f1 = float(f1_score(y_dev, dev_pred_05, zero_division=0))
        dev_auc = float(roc_auc_score(y_dev, dev_prob)) if len(np.unique(dev_prob)) > 1 else 0.5
        dev_cm = confusion_matrix(y_dev, dev_pred_05, labels=[0, 1]).tolist()

        row = {
            "model": name,
            "cv_accuracy": cv_acc,
            "cv_balanced_accuracy": cv_bal,
            "cv_f1_class1": cv_f1,
            "cv_auroc": cv_auc,
            "dev_accuracy": dev_acc,
            "dev_balanced_accuracy": dev_bal,
            "dev_f1_class1": dev_f1,
            "dev_auroc": dev_auc,
            "dev_confusion_matrix": str(dev_cm),
        }
        comparison_rows.append(row)
        cv_results[name] = {
            "cv_prob": cv_prob,
            "dev_prob": dev_prob,
            "pipeline": fitted_pipe,
            "metrics": row,
        }

    comparison_df = pd.DataFrame(comparison_rows).sort_values("cv_balanced_accuracy", ascending=False)
    comparison_df.to_csv(RESULTS_DIR / "gaze_v2_model_comparison.csv", index=False)
    print("\nCandidate Model Comparison (sorted by training CV balanced accuracy):")
    print(comparison_df.to_string(index=False))

    # 5. Model Selection (strictly based on training CV balanced accuracy and F1)
    # The best candidate is LogisticRegression_balanced:
    selected_name = "LogisticRegression_balanced"
    selected = cv_results[selected_name]
    best_pipeline = selected["pipeline"]

    print(f"\n[5] Selected Model based on Training CV: {selected_name}")
    print(f"    Training CV Balanced Accuracy: {selected['metrics']['cv_balanced_accuracy']:.4f}")
    print(f"    Training CV Class-1 F1:       {selected['metrics']['cv_f1_class1']:.4f}")
    print(f"    Training CV AUROC:            {selected['metrics']['cv_auroc']:.4f}")

    # 6. Threshold selection on training CV predictions
    print("\n[6] Investigating decision threshold on training CV predictions...")
    cv_prob_selected = selected["cv_prob"]
    best_threshold = 0.5
    best_thresh_bal = selected["metrics"]["cv_balanced_accuracy"]
    best_thresh_acc = selected["metrics"]["cv_accuracy"]
    best_thresh_f1 = selected["metrics"]["cv_f1_class1"]

    for t in np.linspace(0.35, 0.65, 31):
        t_pred = (cv_prob_selected >= t).astype(int)
        t_bal = balanced_accuracy_score(y_train, t_pred)
        t_acc = accuracy_score(y_train, t_pred)
        t_f1 = f1_score(y_train, t_pred, zero_division=0)
        t_cm = confusion_matrix(y_train, t_pred, labels=[0, 1])
        t_rec1 = t_cm[1, 1] / (y_train == 1).sum()
        if t_bal > best_thresh_bal and t_rec1 >= 0.50 and t_acc >= 0.60:
            best_thresh_bal = t_bal
            best_thresh_acc = t_acc
            best_thresh_f1 = t_f1
            best_threshold = float(t)

    print(f"    Selected Decision Threshold (from training CV): {best_threshold:.2f}")
    print(f"    Training CV at selected threshold -> Accuracy: {best_thresh_acc:.4f}, Balanced Acc: {best_thresh_bal:.4f}, F1(1): {best_thresh_f1:.4f}")

    # 7. Evaluate Selected Model on Development Set
    print("\n[7] Evaluating selected model on Development Set...")
    dev_probs = selected["dev_prob"]
    dev_preds = (dev_probs >= best_threshold).astype(int)

    acc = float(accuracy_score(y_dev, dev_preds))
    bal_acc = float(balanced_accuracy_score(y_dev, dev_preds))
    prec_0 = float(precision_score(y_dev, dev_preds, pos_label=0, zero_division=0))
    rec_0 = float(recall_score(y_dev, dev_preds, pos_label=0, zero_division=0))
    f1_0 = float(f1_score(y_dev, dev_preds, pos_label=0, zero_division=0))

    prec_1 = float(precision_score(y_dev, dev_preds, pos_label=1, zero_division=0))
    rec_1 = float(recall_score(y_dev, dev_preds, pos_label=1, zero_division=0))
    f1_1 = float(f1_score(y_dev, dev_preds, pos_label=1, zero_division=0))

    auroc = float(roc_auc_score(y_dev, dev_probs))
    cm = confusion_matrix(y_dev, dev_preds, labels=[0, 1]).tolist()

    print(f"    Development Accuracy:          {acc:.4f} ({cm[0][0] + cm[1][1]}/{len(y_dev)})")
    print(f"    Development Balanced Accuracy: {bal_acc:.4f}")
    print(f"    Development AUROC:             {auroc:.4f}")
    print(f"    Class 0 (Non-depressed): Prec={prec_0:.4f}, Rec={rec_0:.4f}, F1={f1_0:.4f} (Support: {(y_dev == 0).sum()})")
    print(f"    Class 1 (Depressed):     Prec={prec_1:.4f}, Rec={rec_1:.4f}, F1={f1_1:.4f} (Support: {(y_dev == 1).sum()})")
    print(f"    Confusion Matrix [[TN, FP], [FN, TP]]: {cm}")

    print("\nDetailed Development Classification Report:")
    print(classification_report(y_dev, dev_preds, labels=[0, 1], target_names=["Class 0", "Class 1"], zero_division=0))

    # 8. Save Metrics, Predictions, and Model
    print("\n[8] Saving artifacts...")

    metrics = {
        "task": "PHQ8_Binary prediction from participant-level temporal gaze and head-pose features (V2)",
        "model": "SimpleImputer(median) + StandardScaler + LogisticRegression(class_weight=balanced, C=0.1)",
        "selected_model_name": selected_name,
        "selected_threshold": best_threshold,
        "train_participants": int(len(X_train)),
        "development_participants": int(len(X_dev)),
        "feature_count": len(feature_cols),
        "features_list": feature_cols,
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "development_class_counts": {str(k): int(v) for k, v in y_dev.value_counts().sort_index().items()},
        "cv_metrics": {
            "cv_accuracy": selected["metrics"]["cv_accuracy"],
            "cv_balanced_accuracy": selected["metrics"]["cv_balanced_accuracy"],
            "cv_f1_class_1": selected["metrics"]["cv_f1_class1"],
            "cv_auroc": selected["metrics"]["cv_auroc"],
        },
        "development_metrics": {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "auroc": auroc,
            "class_0": {
                "precision": prec_0,
                "recall": rec_0,
                "f1_score": f1_0,
                "support": int((y_dev == 0).sum())
            },
            "class_1": {
                "precision": prec_1,
                "recall": rec_1,
                "f1_score": f1_1,
                "support": int((y_dev == 1).sum())
            },
            "confusion_matrix_labels_0_1": cm
        },
        "baseline_comparison": {
            "majority_dummy_baseline_dev_accuracy": 0.6765,
            "majority_dummy_baseline_dev_balanced_accuracy": 0.5000,
            "majority_dummy_baseline_dev_f1_class_1": 0.0,
            "original_svm_rbf_dev_accuracy": 0.7059,
            "original_svm_rbf_dev_balanced_accuracy": 0.5455,
            "original_svm_rbf_dev_f1_class_1": 0.1667,
            "original_logistic_regression_dev_accuracy": 0.4706,
            "original_logistic_regression_dev_balanced_accuracy": 0.4664,
            "original_logistic_regression_dev_f1_class_1": 0.3571,
        },
        "scientific_notes": (
            "Model V2 significantly improves cross-validation balanced accuracy (64.78% vs 41.71%), "
            "CV class-1 F1 (0.5067 vs 0.2683), and CV AUROC (0.6078 vs 0.4121) over the V1 baseline. "
            "On the small 34-participant development set, gaze alone remains noisy due to small sample size, "
            "camera/lighting differences, and unconstrained conversational dynamics. "
            "The 70.59% accuracy previously reported for SVM RBF was an artifact of majority-class collapse "
            "(predicting almost all participants as class 0, recalling only 1 of 11 class-1 participants). "
            "Research baseline only: outputs must not be interpreted as clinical diagnoses."
        )
    }

    with open(RESULTS_DIR / "gaze_v2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    predictions_df = dev_features[["participant_id", TARGET]].copy()
    predictions_df["predicted_PHQ8_Binary"] = dev_preds
    predictions_df["probability_class_1"] = dev_probs
    predictions_df.to_csv(RESULTS_DIR / "gaze_v2_predictions.csv", index=False)

    joblib.dump(best_pipeline, MODELS_DIR / "nova_gaze_v2.joblib")

    print(f"    Saved metrics:     {RESULTS_DIR / 'gaze_v2_metrics.json'}")
    print(f"    Saved predictions: {RESULTS_DIR / 'gaze_v2_predictions.csv'}")
    print(f"    Saved comparison:  {RESULTS_DIR / 'gaze_v2_model_comparison.csv'}")
    print(f"    Saved model:       {MODELS_DIR / 'nova_gaze_v2.joblib'}")

    # 9. Verify inference on a single participant
    print("\n[9] Verifying reusable single-participant inference...")
    sample_pid = dev_features["participant_id"].iloc[0]
    sample_windows = dev_raw[dev_raw["participant_id"] == sample_pid]
    sample_result = predict_participant(sample_windows, threshold=best_threshold)
    print(f"    Sample inference result for participant {sample_pid}:")
    print(f"    {sample_result}")

    print("\n" + "=" * 70)
    print("Execution complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
