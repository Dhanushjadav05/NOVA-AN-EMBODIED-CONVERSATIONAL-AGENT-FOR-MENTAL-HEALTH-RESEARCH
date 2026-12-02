import sys
import logging
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.config import settings
from app.services.audio_model_service import AUDIO_FEATURE_COLUMNS
from app.services.face_model_service import face_model_service
from app.services.gaze_model_service import GAZE_FEATURE_COLUMNS
from app.services.fusion_transformer_service import MultimodalFusionTransformer, fusion_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainFusion")

def load_and_align_datasets():
    logger.info("Loading Audio datasets...")
    audio_train = pd.read_csv(settings.AUDIO_MODEL_DIR / "data" / "features" / "train_participant_features.csv")
    audio_dev = pd.read_csv(settings.AUDIO_MODEL_DIR / "data" / "features" / "development_participant_features.csv")

    logger.info("Loading Gaze datasets...")
    gaze_train_raw = pd.read_csv(settings.GAZE_MODEL_DIR / "data" / "features" / "gaze_windows_train.csv")
    gaze_train = gaze_train_raw.groupby("participant_id").mean(numeric_only=True).reset_index()

    gaze_dev_raw = pd.read_csv(settings.GAZE_MODEL_DIR / "data" / "features" / "gaze_windows_development.csv")
    gaze_dev = gaze_dev_raw.groupby("participant_id").mean(numeric_only=True).reset_index()

    # Align on participant_id
    train_ids = sorted(list(set(audio_train["participant_id"]).intersection(set(gaze_train["participant_id"]))))
    dev_ids = sorted(list(set(audio_dev["participant_id"]).intersection(set(gaze_dev["participant_id"]))))

    logger.info(f"Aligned Train participants: {len(train_ids)}, Dev participants: {len(dev_ids)}")

    # Extract Face features for train and dev participants if available from raw files
    face_raw_dir = settings.FACE_MODEL_DIR / "data" / "raw"

    def get_features_for_split(p_ids, df_audio, df_gaze):
        X_audio = []
        X_face = []
        X_gaze = []
        y = []

        for pid in p_ids:
            # Audio row
            a_row = df_audio[df_audio["participant_id"] == pid]
            a_vals = a_row[AUDIO_FEATURE_COLUMNS].values[0] if not a_row.empty else np.zeros(64)
            X_audio.append(a_vals)

            # Target label
            label = int(a_row["PHQ8_Binary"].values[0]) if "PHQ8_Binary" in a_row.columns else 0
            y.append(label)

            # Gaze row
            g_row = df_gaze[df_gaze["participant_id"] == pid]
            g_vals = g_row[GAZE_FEATURE_COLUMNS].values[0] if not g_row.empty else np.zeros(16)
            X_gaze.append(g_vals)

            # Face row (Extract from OpenFace CLNF AUs text if available)
            face_file = face_raw_dir / f"{pid}_P" / f"{pid}_CLNF_AUs.txt"
            pose_file = face_raw_dir / f"{pid}_P" / f"{pid}_CLNF_pose.txt"
            
            if face_file.exists():
                try:
                    df_aus = pd.read_csv(face_file)
                    df_aus.columns = df_aus.columns.str.strip()
                    if pose_file.exists():
                        df_pose = pd.read_csv(pose_file)
                        df_pose.columns = df_pose.columns.str.strip()
                        for p in ["Rx", "Ry", "Rz"]:
                            if p in df_pose.columns:
                                df_aus[p] = df_pose[p]
                    f_dict = face_model_service.extract_features_from_temporal_df(df_aus)
                    f_vals = [f_dict.get(k, 0.0) for k in face_model_service.selected_features]
                except Exception:
                    f_vals = np.zeros(35)
            else:
                f_vals = np.zeros(35)
            X_face.append(f_vals)

        return np.array(X_audio, dtype=np.float32), np.array(X_face, dtype=np.float32), np.array(X_gaze, dtype=np.float32), np.array(y, dtype=np.int64)

    X_a_train, X_f_train, X_g_train, y_train = get_features_for_split(train_ids, audio_train, gaze_train)
    X_a_dev, X_f_dev, X_g_dev, y_dev = get_features_for_split(dev_ids, audio_dev, gaze_dev)

    return (X_a_train, X_f_train, X_g_train, y_train), (X_a_dev, X_f_dev, X_g_dev, y_dev)

def train_fusion_model():
    logger.info("=== STARTING MULTIMODAL FUSION TRANSFORMER TRAINING ===")
    (X_a_tr, X_f_tr, X_g_tr, y_tr), (X_a_dev, X_f_dev, X_g_dev, y_dev) = load_and_align_datasets()

    # Fit scalers strictly on training data
    scaler_a = StandardScaler().fit(X_a_tr)
    scaler_f = StandardScaler().fit(X_f_tr)
    scaler_g = StandardScaler().fit(X_g_tr)

    X_a_tr_s = scaler_a.transform(X_a_tr)
    X_f_tr_s = scaler_f.transform(X_f_tr)
    X_g_tr_s = scaler_g.transform(X_g_tr)

    X_a_dev_s = scaler_a.transform(X_a_dev)
    X_f_dev_s = scaler_f.transform(X_f_dev)
    X_g_dev_s = scaler_g.transform(X_g_dev)

    # Class weighting for balance
    n_0 = np.sum(y_tr == 0)
    n_1 = np.sum(y_tr == 1)
    class_weights = torch.tensor([len(y_tr) / (2.0 * n_0), len(y_tr) / (2.0 * n_1)], dtype=torch.float32)

    model = MultimodalFusionTransformer(d_audio=64, d_face=35, d_gaze=16, d_model=64, nhead=4, num_encoder_layers=2)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    train_ds = TensorDataset(
        torch.tensor(X_a_tr_s, dtype=torch.float32),
        torch.tensor(X_f_tr_s, dtype=torch.float32),
        torch.tensor(X_g_tr_s, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long)
    )
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)

    model.train()
    for epoch in range(40):
        total_loss = 0.0
        for b_a, b_f, b_g, b_y in train_loader:
            optimizer.zero_grad()
            _, logits = model(x_audio=b_a, x_face=b_f, x_gaze=b_g)
            loss = criterion(logits, b_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

    # Evaluate on Development Split (15 participants)
    model.eval()
    with torch.no_grad():
        t_a_dev = torch.tensor(X_a_dev_s, dtype=torch.float32)
        t_f_dev = torch.tensor(X_f_dev_s, dtype=torch.float32)
        t_g_dev = torch.tensor(X_g_dev_s, dtype=torch.float32)

        _, dev_logits = model(x_audio=t_a_dev, x_face=t_f_dev, x_gaze=t_g_dev)
        dev_probs = torch.softmax(dev_logits, dim=-1)[:, 1].cpu().numpy()
        dev_preds = torch.argmax(dev_logits, dim=-1).cpu().numpy()

    acc = accuracy_score(y_dev, dev_preds)
    bal_acc = balanced_accuracy_score(y_dev, dev_preds)
    f1 = f1_score(y_dev, dev_preds, pos_label=1, zero_division=0)
    try:
        auroc = roc_auc_score(y_dev, dev_probs)
    except Exception:
        auroc = 0.5

    metrics = {
        "train_participants": len(y_tr),
        "development_participants": len(y_dev),
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "f1_class_1": round(float(f1), 4),
        "auroc": round(float(auroc), 4)
    }

    logger.info(f"Training Complete! Dev Metrics: {metrics}")

    # Save trained checkpoint and scalers
    fusion_service.model = model
    fusion_service.is_trained = True
    fusion_service.save_checkpoint(training_metrics=metrics)

    # Save scalers for live inference
    scalers_path = settings.DATA_DIR / "models" / "fusion_scalers.joblib"
    import joblib
    joblib.dump({"audio": scaler_a, "face": scaler_f, "gaze": scaler_g}, scalers_path)
    logger.info(f"Saved scalers to {scalers_path}")

    return metrics

if __name__ == "__main__":
    train_fusion_model()
