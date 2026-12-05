import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd
import torch
import torch.nn as nn

from src.utils import seed_everything, count_parameters
from src.dataset import EEGClipDataset
from src.models_cnn import TemporalCNNBaseline
from src.models_transformer import EEGTransformerClassifier


def run_correctness_and_overfit_checks(manifest_path: str = "results/manifest.csv", stats_path: str = "results/preprocessing_stats.npz"):
    print("=== 1. ARCHITECTURAL SHAPE & PARAMETER VERIFICATION ===")
    for name, C, T in [("400Hz_Dog1_Config", 16, 400), ("5000Hz_Patient3_Config", 55, 5000)]:
        cnn = TemporalCNNBaseline(in_channels=C, seq_len=T, base_width=32, dropout=0.1)
        tf_main = EEGTransformerClassifier(in_channels=C, seq_len=T, d_model=64, num_heads=4, num_layers=2, dropout=0.1, use_pos_embed=True)
        tf_ablate = EEGTransformerClassifier(in_channels=C, seq_len=T, d_model=64, num_heads=4, num_layers=2, dropout=0.1, use_pos_embed=False)

        print(f"\n--- {name} (C={C}, T={T}) ---")
        print("CNN Params:", count_parameters(cnn))
        print("Main Transformer Params:", count_parameters(tf_main))
        print("Ablation Transformer (No Pos Embed) Params:", count_parameters(tf_ablate))

        for B in [2, 8]:
            x_syn = torch.randn(B, C, T)
            cnn_shapes = cnn.trace_shapes(x_syn)
            logits, attn_maps, tf_shapes = tf_main.forward_with_details(x_syn)
            assert logits.shape == (B,), f"Expected logits ({B},), got {logits.shape}"
            assert attn_maps[0].shape == (B, 4, 26, 26), f"Unexpected attn shape {attn_maps[0].shape}"
            if B == 2:
                print(f"  CNN Shape Trace (B={B}): {cnn_shapes}")
                print(f"  Transformer Shape Trace (B={B}): {tf_shapes}")

        loss_fn = nn.BCEWithLogitsLoss()
        for model_label, model in [("CNN", cnn), ("Transformer", tf_main)]:
            model.zero_grad()
            x_g = torch.randn(4, C, T)
            y_g = torch.tensor([0.0, 1.0, 0.0, 1.0])
            out = model(x_g)
            loss = loss_fn(out, y_g)
            assert torch.isfinite(loss).item(), f"{model_label} loss not finite!"
            loss.backward()
            for pname, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, f"{model_label} missing grad for {pname}"
                    assert torch.isfinite(p.grad).all().item(), f"{model_label} non-finite grad for {pname}"
        print(f"  Gradient & finite loss check: PASS (all trainable parameters received finite gradients)")

    print("\n=== 2. REAL-DATA TINY-BATCH OVERFITTING TEST (DOG_1 & PATIENT_4 TRAIN SPLITS) ===")
    if os.path.exists(manifest_path) and os.path.exists(stats_path):
        manifest_df = pd.read_csv(manifest_path)
        for subj, C, T in [("Dog_1", 16, 400), ("Patient_4", 72, 5000)]:
            seed_everything(42)
            ds = EEGClipDataset(manifest_df, subj, "train", stats_path)
            pos_idx = [i for i, y in enumerate(ds.labels) if y == 1.0][:4]
            neg_idx = [i for i, y in enumerate(ds.labels) if y == 0.0][:4]
            batch_idx = pos_idx + neg_idx
            x_real = torch.stack([ds[i][0] for i in batch_idx], dim=0)
            y_real = torch.stack([ds[i][1] for i in batch_idx], dim=0)

            for m_name, model in [
                ("CNN", TemporalCNNBaseline(C, T, base_width=32, dropout=0.0)),
                ("Transformer", EEGTransformerClassifier(C, T, d_model=64, num_heads=4, num_layers=2, dropout=0.0, use_pos_embed=True)),
            ]:
                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
                loss_fn = nn.BCEWithLogitsLoss()
                model.train()
                init_loss = None
                for step in range(80):
                    opt.zero_grad()
                    logits = model(x_real)
                    loss = loss_fn(logits, y_real)
                    if step == 0:
                        init_loss = float(loss.item())
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    final_logits = model(x_real)
                    final_loss = float(loss_fn(final_logits, y_real).item())
                    preds = (torch.sigmoid(final_logits) >= 0.5).float()
                    acc = float((preds == y_real).float().mean().item()) * 100.0
                print(f"  {subj} | {m_name:11s} | Real batch (n=8) | Init Loss: {init_loss:.4f} -> Final Loss: {final_loss:.6f} | Acc: {acc:.1f}%")
                assert final_loss < 0.02 and acc == 100.0, f"Failed to overfit real batch on {subj} {m_name}!"
                del model, opt
    else:
        print("  Manifest not found; skipping real-data batch overfit test (synthetic smoke test passed).")


if __name__ == "__main__":
    run_correctness_and_overfit_checks()