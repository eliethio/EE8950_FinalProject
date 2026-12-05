import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import get_device
from src.dataset import EEGClipDataset
from src.models_transformer import EEGTransformerClassifier

SUBJECTS = ["Dog_1", "Patient_3", "Patient_4", "Patient_6"]


def generate_step3_artifacts(
    manifest_path: str = "results/manifest.csv",
    stats_path: str = "results/preprocessing_stats.npz",
    out_dir: str = "results",
    ckpt_dir: str = "checkpoints",
    seed: int = 42,
):
    fig_dir = os.path.join(out_dir, "figures")
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    metrics_df = pd.read_csv(os.path.join(tab_dir, "run_metrics.csv"))
    tf_df = metrics_df[(metrics_df["model_type"] == "transformer_main") & (metrics_df["seed"] == seed)].copy()
    cnn_df = metrics_df[(metrics_df["model_type"] == "cnn") & (metrics_df["seed"] == seed)].copy()

    tf_df["Subject"] = pd.Categorical(tf_df["subject"], categories=SUBJECTS, ordered=True)
    tf_df = tf_df.sort_values("Subject").reset_index(drop=True)
    cnn_map = {r["subject"]: r for _, r in cnn_df.iterrows()}

    # 1. Summary Table + Head-to-Head Comparison vs CNN
    rows = []
    for _, r in tf_df.iterrows():
        s = r["subject"]
        c = cnn_map[s]
        rows.append({
            "Subject": s,
            "Params": int(r["total_params"]),
            "Best_Epoch": int(r["best_epoch"]),
            "Train_Time_Sec": round(float(r["train_time_sec"]), 2),
            "Val_AUROC": round(float(r["val_best_auroc"]), 4),
            "Frozen_Thr": round(float(r["frozen_threshold"]), 4),
            "Test_Prev_Pct": round(float(r["test_ictal_prevalence_pct"]), 2),
            "Test_AUROC": round(float(r["test_auroc"]), 4),
            "Delta_AUROC_vs_CNN": round(float(r["test_auroc"] - c["test_auroc"]), 4),
            "Test_PR_AUC": round(float(r["test_pr_auc_ap"]), 4),
            "Delta_PRAUC_vs_CNN": round(float(r["test_pr_auc_ap"] - c["test_pr_auc_ap"]), 4),
            "Test_Sens_Pct": round(float(r["test_sensitivity_pct"]), 2),
            "Test_Spec_Pct": round(float(r["test_specificity_pct"]), 2),
            "Test_F1_Pct": round(float(r["test_f1_pct"]), 2),
            "Delta_F1_vs_CNN": round(float(r["test_f1_pct"] - c["test_f1_pct"]), 2),
            "TN": int(r["test_tn"]),
            "FP": int(r["test_fp"]),
            "FN": int(r["test_fn"]),
            "TP": int(r["test_tp"]),
        })

    macro_row = {
        "Subject": "Macro Average",
        "Params": int(round(tf_df["total_params"].mean())),
        "Best_Epoch": round(float(tf_df["best_epoch"].mean()), 1),
        "Train_Time_Sec": round(float(tf_df["train_time_sec"].mean()), 2),
        "Val_AUROC": round(float(tf_df["val_best_auroc"].mean()), 4),
        "Frozen_Thr": round(float(tf_df["frozen_threshold"].mean()), 4),
        "Test_Prev_Pct": round(float(tf_df["test_ictal_prevalence_pct"].mean()), 2),
        "Test_AUROC": round(float(tf_df["test_auroc"].mean()), 4),
        "Delta_AUROC_vs_CNN": round(float(tf_df["test_auroc"].mean() - cnn_df["test_auroc"].mean()), 4),
        "Test_PR_AUC": round(float(tf_df["test_pr_auc_ap"].mean()), 4),
        "Delta_PRAUC_vs_CNN": round(float(tf_df["test_pr_auc_ap"].mean() - cnn_df["test_pr_auc_ap"].mean()), 4),
        "Test_Sens_Pct": round(float(tf_df["test_sensitivity_pct"].mean()), 2),
        "Test_Spec_Pct": round(float(tf_df["test_specificity_pct"].mean()), 2),
        "Test_F1_Pct": round(float(tf_df["test_f1_pct"].mean()), 2),
        "Delta_F1_vs_CNN": round(float(tf_df["test_f1_pct"].mean() - cnn_df["test_f1_pct"].mean()), 2),
        "TN": int(tf_df["test_tn"].sum()),
        "FP": int(tf_df["test_fp"].sum()),
        "FN": int(tf_df["test_fn"].sum()),
        "TP": int(tf_df["test_tp"].sum()),
    }
    summary_table = pd.DataFrame(rows + [macro_row])
    table_path = os.path.join(tab_dir, "table3_transformer_summary.csv")
    summary_table.to_csv(table_path, index=False)
    print(f"Saved Step 3 summary table to: {table_path}")
    print(summary_table.to_string(index=False))

    # 2. Learning Curves (2x4 grid)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2), sharex=True)
    for col_i, subj in enumerate(SUBJECTS):
        run_id = f"{subj}_transformer_main_seed{seed}"
        ep_df = pd.read_csv(os.path.join(tab_dir, "epoch_logs", f"{run_id}_epochs.csv"))
        best_ep = int(tf_df[tf_df["subject"] == subj]["best_epoch"].iloc[0])

        ax_loss = axes[0, col_i]
        ax_loss.plot(ep_df["epoch"], ep_df["train_loss"], label="Train Loss", color="#1f77b4", linewidth=1.8)
        ax_loss.plot(ep_df["epoch"], ep_df["val_loss"], label="Val Loss", color="#ff7f0e", linewidth=1.8)
        ax_loss.axvline(best_ep, color="#2ca02c", linestyle="--", linewidth=1.2, label=f"Best Ep ({best_ep})")
        ax_loss.set_title(f"{subj} — Loss", fontsize=11, fontweight="bold")
        ax_loss.grid(True, alpha=0.3)
        if col_i == 0:
            ax_loss.set_ylabel("Weighted BCE Loss", fontsize=10)
        if col_i == 3:
            ax_loss.legend(loc="upper right", fontsize=8.5)

        ax_auc = axes[1, col_i]
        ax_auc.plot(ep_df["epoch"], ep_df["val_auroc"], label="Val AUROC", color="#2ca02c", linewidth=1.8)
        ax_auc.plot(ep_df["epoch"], ep_df["val_pr_auc"], label="Val PR-AUC", color="#9467bd", linewidth=1.5, linestyle="-.")
        ax_auc.axvline(best_ep, color="#2ca02c", linestyle="--", linewidth=1.2)
        ax_auc.set_title(f"{subj} — Val AUROC / PR-AUC", fontsize=11, fontweight="bold")
        ax_auc.set_xlabel("Epoch", fontsize=10)
        ax_auc.set_ylim(0.0, 1.05)
        ax_auc.grid(True, alpha=0.3)
        if col_i == 0:
            ax_auc.set_ylabel("Validation Score", fontsize=10)
        if col_i == 3:
            ax_auc.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Step 3: Custom EEG Transformer Learning Curves Across Subjects (Seed = 42)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    lc_path = os.path.join(fig_dir, "step3_transformer_learning_curves.png")
    plt.savefig(lc_path, dpi=200)
    plt.close(fig)
    print(f"Saved Transformer learning curves to: {lc_path}")

    # 3. Held-Out Test Confusion Matrices (1x4 grid)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0))
    for col_i, subj in enumerate(SUBJECTS):
        r = tf_df[tf_df["subject"] == subj].iloc[0]
        cm = np.array([[int(r["test_tn"]), int(r["test_fp"])],
                       [int(r["test_fn"]), int(r["test_tp"])]])
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        ax = axes[col_i]
        ax.imshow(cm_norm, cmap="Purples", vmin=0.0, vmax=1.0)
        for i in range(2):
            for j in range(2):
                txt_color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)",
                        ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Inter", "Pred Ictal"], fontsize=9)
        if col_i == 0:
            ax.set_yticklabels(["True Inter", "True Ictal"], fontsize=9)
        else:
            ax.set_yticklabels(["", ""])
        ax.set_title(f"{subj}\nAUROC={r['test_auroc']:.3f} | F1={r['test_f1_pct']:.1f}%", fontsize=10.5, fontweight="bold")

    fig.suptitle("Step 3: Custom EEG Transformer Held-Out Test Confusion Matrices (Frozen Thresholds)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    cm_path = os.path.join(fig_dir, "step3_transformer_confusion_matrices.png")
    plt.savefig(cm_path, dpi=200)
    plt.close(fig)
    print(f"Saved Transformer confusion matrices to: {cm_path}")

    # 4. Trained Attention Map Inspection Across Subjects (Step 3C)
    device = get_device()
    manifest_df = pd.read_csv(manifest_path)
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.8))
    time_ms = np.arange(25) * 40.0 + 20.0  # 25 tokens x 40 ms centers

    for col_i, subj in enumerate(SUBJECTS):
        r = tf_df[tf_df["subject"] == subj].iloc[0]
        C, T = int(r["in_channels"]), int(r["seq_len"])
        model = EEGTransformerClassifier(
            in_channels=C, seq_len=T, d_model=64, num_heads=4, num_layers=2, num_tokens=25, dropout=0.1, use_pos_embed=True
        ).to(device)
        ckpt_path = os.path.join(ckpt_dir, f"{subj}_transformer_main_seed{seed}_best.pt")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()

        test_ds = EEGClipDataset(manifest_df, subj, "test", stats_path)
        ic_idx = [i for i, y in enumerate(test_ds.labels) if y == 1.0][:32]
        ii_idx = [i for i, y in enumerate(test_ds.labels) if y == 0.0][:32]

        with torch.no_grad():
            x_ic = torch.stack([test_ds[i][0] for i in ic_idx], dim=0).to(device)
            x_ii = torch.stack([test_ds[i][0] for i in ii_idx], dim=0).to(device)
            _, attn_ic, _ = model.forward_with_details(x_ic)
            _, attn_ii, _ = model.forward_with_details(x_ii)

        # Top row: Layer 2 head-averaged attention matrix on ictal test clips (26 x 26)
        l2_ic_mat = attn_ic[1].mean(dim=(0, 1)).cpu().numpy()
        ax_mat = axes[0, col_i]
        im = ax_mat.imshow(l2_ic_mat, cmap="viridis", aspect="auto")
        ax_mat.set_title(f"{subj} — Layer 2 Attn (Ictal)", fontsize=10.5, fontweight="bold")
        ax_mat.set_xlabel("Key Token (0=[CLS], 1..25=40ms)", fontsize=8.5)
        if col_i == 0:
            ax_mat.set_ylabel("Query Token", fontsize=9)
        plt.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)

        # Bottom row: Layer 2 [CLS] -> 25 temporal patch attention weights (Ictal vs Interictal)
        cls_ic = attn_ic[1][:, :, 0, 1:].mean(dim=(0, 1)).cpu().numpy()
        cls_ii = attn_ii[1][:, :, 0, 1:].mean(dim=(0, 1)).cpu().numpy()
        ax_cls = axes[1, col_i]
        ax_cls.plot(time_ms, cls_ii, label="Interictal (n=32)", color="#1f77b4", linewidth=1.8, marker="o", markersize=3)
        ax_cls.plot(time_ms, cls_ic, label="Ictal (n=32)", color="#d62728", linewidth=1.8, marker="s", markersize=3)
        ax_cls.set_title(f"{subj} — [CLS] Temporal Attention", fontsize=10.5, fontweight="bold")
        ax_cls.set_xlabel("Clip Time (ms)", fontsize=9)
        ax_cls.grid(True, alpha=0.3)
        if col_i == 0:
            ax_cls.set_ylabel("Mean [CLS] Attn Weight", fontsize=9)
        if col_i == 3:
            ax_cls.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Step 3C: Trained Transformer Layer-2 Attention Matrices & [CLS] Temporal Focus (Held-Out Test)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    attn_path = os.path.join(fig_dir, "step3_attention_inspection.png")
    plt.savefig(attn_path, dpi=200)
    plt.close(fig)
    print(f"Saved attention inspection figure to: {attn_path}")


if __name__ == "__main__":
    generate_step3_artifacts()