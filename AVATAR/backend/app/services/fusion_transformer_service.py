import json
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple

from app.config import settings

logger = logging.getLogger(__name__)

class MultimodalFusionTransformer(nn.Module):
    """
    PyTorch Multimodal Fusion Transformer for Behavioral Research.
    Projects 64-dim Audio, 35-dim Facial, and 16-dim Gaze feature vectors into a shared
    latent dimension and fuses them via multi-head cross-modal self-attention.
    """
    def __init__(
        self,
        d_audio: int = 64,
        d_face: int = 35,
        d_gaze: int = 16,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.d_audio = d_audio
        self.d_face = d_face
        self.d_gaze = d_gaze

        # Modality input projections
        self.audio_proj = nn.Sequential(
            nn.Linear(d_audio, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.face_proj = nn.Sequential(
            nn.Linear(d_face, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.gaze_proj = nn.Sequential(
            nn.Linear(d_gaze, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Modality identifier embeddings: 0=Audio, 1=Face, 2=Gaze
        self.modality_emb = nn.Embedding(3, d_model)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )

        # Fused Research Heads
        self.fusion_norm = nn.LayerNorm(d_model)
        self.classifier_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2)
        )

    def forward(
        self,
        x_audio: Optional[torch.Tensor] = None,
        x_face: Optional[torch.Tensor] = None,
        x_gaze: Optional[torch.Tensor] = None,
        modality_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        Args:
            x_audio: (batch_size, 64) or None
            x_face:  (batch_size, 35) or None
            x_gaze:  (batch_size, 16) or None
            modality_mask: (batch_size, 3) boolean tensor (True = mask/missing, False = valid)
        Returns:
            fused_representation: (batch_size, d_model)
            logits: (batch_size, 2)
        """
        batch_size = 1
        device = next(self.parameters()).device

        if x_audio is not None:
            batch_size = x_audio.shape[0]
        elif x_face is not None:
            batch_size = x_face.shape[0]
        elif x_gaze is not None:
            batch_size = x_gaze.shape[0]

        # Prepare tokens
        tokens = []
        default_mask = []

        # Audio token
        if x_audio is not None:
            tok_a = self.audio_proj(x_audio) + self.modality_emb(torch.tensor(0, device=device))
            tokens.append(tok_a.unsqueeze(1))
            default_mask.append(False)
        else:
            dummy_a = torch.zeros(batch_size, 1, self.d_model, device=device)
            tokens.append(dummy_a)
            default_mask.append(True)

        # Face token
        if x_face is not None:
            tok_f = self.face_proj(x_face) + self.modality_emb(torch.tensor(1, device=device))
            tokens.append(tok_f.unsqueeze(1))
            default_mask.append(False)
        else:
            dummy_f = torch.zeros(batch_size, 1, self.d_model, device=device)
            tokens.append(dummy_f)
            default_mask.append(True)

        # Gaze token
        if x_gaze is not None:
            tok_g = self.gaze_proj(x_gaze) + self.modality_emb(torch.tensor(2, device=device))
            tokens.append(tok_g.unsqueeze(1))
            default_mask.append(False)
        else:
            dummy_g = torch.zeros(batch_size, 1, self.d_model, device=device)
            tokens.append(dummy_g)
            default_mask.append(True)

        # Stack into sequence: (batch_size, 3, d_model)
        seq = torch.cat(tokens, dim=1)

        # Attention mask
        if modality_mask is None:
            mask = torch.tensor([default_mask] * batch_size, dtype=torch.bool, device=device)
        else:
            mask = modality_mask.to(device)

        # If all modalities are missing for a batch item, unmask all to prevent NaN in softmax
        all_masked = mask.all(dim=-1, keepdim=True)
        effective_mask = mask.clone()
        effective_mask[all_masked.squeeze(-1)] = False

        # Transformer encoding
        encoded = self.transformer_encoder(seq, src_key_padding_mask=effective_mask)

        # Mean pooling over valid modalities
        weights = (~effective_mask).unsqueeze(-1).float()
        sum_weights = weights.sum(dim=1).clamp(min=1.0)
        fused = (encoded * weights).sum(dim=1) / sum_weights
        fused = self.fusion_norm(fused)

        # Classification logits
        logits = self.classifier_head(fused)

        return fused, logits


class FusionTransformerService:
    def __init__(self):
        self.models_dir = settings.DATA_DIR / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.models_dir / "nova_fusion_transformer.pt"
        self.config_path = self.models_dir / "fusion_transformer_config.json"
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[MultimodalFusionTransformer] = None
        self.is_trained: bool = False
        self.model_version: str = "nova_fusion_transformer_v1"
        self.feature_dims = {"audio": 64, "face": 35, "gaze": 16, "d_model": 64}

        self._init_model()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and (self.checkpoint_path.exists() or self.is_trained)

    def _init_model(self):
        self.model = MultimodalFusionTransformer(
            d_audio=self.feature_dims["audio"],
            d_face=self.feature_dims["face"],
            d_gaze=self.feature_dims["gaze"],
            d_model=self.feature_dims["d_model"]
        ).to(self.device)
        self.model.eval()

        if self.checkpoint_path.exists():
            try:
                ckpt = torch.load(self.checkpoint_path, map_location=self.device)
                self.model.load_state_dict(ckpt["model_state_dict"])
                self.is_trained = ckpt.get("is_trained", True)
                self.model_version = ckpt.get("version", self.model_version)
                logger.info(f"[FUSION] Loaded trained Fusion Transformer checkpoint from {self.checkpoint_path}")
            except Exception as e:
                logger.warning(f"[FUSION] Checkpoint found but failed to load: {e}")
                self.is_trained = False
        else:
            logger.info("[FUSION] Initialized Multimodal Fusion Transformer architecture (untrained baseline checkpoint).")
            self.is_trained = False

    def save_checkpoint(self, training_metrics: Optional[Dict[str, Any]] = None):
        """Saves model weights and configuration."""
        ckpt = {
            "model_state_dict": self.model.state_dict(),
            "config": self.feature_dims,
            "version": self.model_version,
            "is_trained": self.is_trained,
            "training_metrics": training_metrics or {}
        }
        torch.save(ckpt, self.checkpoint_path)
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(ckpt["config"], f, indent=2)
        logger.info(f"[FUSION] Saved checkpoint to {self.checkpoint_path}")

    def fuse(
        self,
        audio_features: Optional[Dict[str, float]] = None,
        face_features: Optional[Dict[str, float]] = None,
        gaze_features: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Executes fusion inference on available modalities.
        Handles missing modalities explicitly and provides research representation.
        """
        if self.model is None:
            self._init_model()

        modalities_used = []
        t_audio = None
        t_face = None
        t_gaze = None

        if audio_features and len(audio_features) > 0 and any(v != 0.0 for v in audio_features.values()):
            modalities_used.append("audio")
            vals = list(audio_features.values())[:self.feature_dims["audio"]]
            if len(vals) < self.feature_dims["audio"]:
                vals = vals + [0.0] * (self.feature_dims["audio"] - len(vals))
            t_audio = torch.tensor([vals], dtype=torch.float32, device=self.device)

        if face_features and len(face_features) > 0 and any(v != 0.0 for v in face_features.values()):
            modalities_used.append("face")
            vals = list(face_features.values())[:self.feature_dims["face"]]
            if len(vals) < self.feature_dims["face"]:
                vals = vals + [0.0] * (self.feature_dims["face"] - len(vals))
            t_face = torch.tensor([vals], dtype=torch.float32, device=self.device)

        if gaze_features and len(gaze_features) > 0 and any(v != 0.0 for v in gaze_features.values()):
            modalities_used.append("gaze")
            vals = list(gaze_features.values())[:self.feature_dims["gaze"]]
            if len(vals) < self.feature_dims["gaze"]:
                vals = vals + [0.0] * (self.feature_dims["gaze"] - len(vals))
            t_gaze = torch.tensor([vals], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            fused, logits = self.model(x_audio=t_audio, x_face=t_face, x_gaze=t_gaze)
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
            fused_vec = fused[0].cpu().numpy().tolist()

        return {
            "available": True,
            "is_trained": self.is_trained,
            "status": "success" if len(modalities_used) > 0 else "zero_modalities_present",
            "modalities_used": modalities_used,
            "modality_count": len(modalities_used),
            "missing_modality_mask": {
                "audio_missing": "audio" not in modalities_used,
                "face_missing": "face" not in modalities_used,
                "gaze_missing": "gaze" not in modalities_used
            },
            "received_dimensions": {
                "audio": len(audio_features) if audio_features else 0,
                "face": len(face_features) if face_features else 0,
                "gaze": len(gaze_features) if gaze_features else 0
            },
            "fused_embedding": [round(x, 4) for x in fused_vec],
            "embedding_dim": len(fused_vec),
            "classification_logits": [round(float(x), 4) for x in logits[0].cpu().numpy()],
            "probabilities": {
                "class_0": round(float(probs[0]), 4),
                "class_1": round(float(probs[1]), 4)
            },
            "model_version": self.model_version
        }

fusion_service = FusionTransformerService()
