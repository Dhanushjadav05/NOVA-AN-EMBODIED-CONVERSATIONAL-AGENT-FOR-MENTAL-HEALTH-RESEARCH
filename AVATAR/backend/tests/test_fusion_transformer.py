import sys
import torch
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.services.fusion_transformer_service import MultimodalFusionTransformer, fusion_service

def test_fusion_transformer_shapes():
    print("=== Testing Fusion Transformer Shapes & Forward Pass ===")
    model = MultimodalFusionTransformer(d_audio=64, d_face=35, d_gaze=16, d_model=64)
    model.eval()

    # Full modalities (batch size = 2)
    x_audio = torch.randn(2, 64)
    x_face = torch.randn(2, 35)
    x_gaze = torch.randn(2, 16)

    fused, logits = model(x_audio=x_audio, x_face=x_face, x_gaze=x_gaze)
    print(f"Full input fused shape: {fused.shape}, logits shape: {logits.shape}")
    assert fused.shape == (2, 64), f"Expected (2, 64), got {fused.shape}"
    assert logits.shape == (2, 2), f"Expected (2, 2), got {logits.shape}"

def test_missing_modalities():
    print("\n=== Testing Missing Modality Masking ===")
    model = MultimodalFusionTransformer(d_audio=64, d_face=35, d_gaze=16, d_model=64)
    model.eval()

    # Case 1: Audio only
    fused_a, _ = model(x_audio=torch.randn(1, 64), x_face=None, x_gaze=None)
    assert fused_a.shape == (1, 64)
    print("Audio only forward pass: OK")

    # Case 2: Face + Gaze only (No Audio)
    fused_fg, _ = model(x_audio=None, x_face=torch.randn(1, 35), x_gaze=torch.randn(1, 16))
    assert fused_fg.shape == (1, 64)
    print("Face + Gaze forward pass: OK")

    # Case 3: All None (Zero modalities)
    fused_none, _ = model(x_audio=None, x_face=None, x_gaze=None)
    assert fused_none.shape == (1, 64)
    print("Zero modalities graceful fallback: OK")

def test_service_interface():
    print("\n=== Testing Fusion Transformer Service Wrapper ===")
    dummy_audio = {f"feat_{i}": 0.5 for i in range(64)}
    dummy_face = {f"face_{i}": 0.2 for i in range(35)}
    dummy_gaze = {f"gaze_{i}": 0.1 for i in range(16)}

    res = fusion_service.fuse(
        audio_features=dummy_audio,
        face_features=dummy_face,
        gaze_features=dummy_gaze
    )
    print(f"Service Fusion Result: modalities={res['modalities_used']}, embedding_dim={res['embedding_dim']}")
    assert res["available"] is True
    assert res["modality_count"] == 3
    assert res["embedding_dim"] == 64
    assert len(res["fused_embedding"]) == 64

if __name__ == "__main__":
    test_fusion_transformer_shapes()
    test_missing_modalities()
    test_service_interface()
    print("\n>>> ALL FUSION TRANSFORMER TESTS PASSED SUCCESSFULLY! <<<")
