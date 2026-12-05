import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUBJECTS = ["Dog_1", "Patient_3", "Patient_4", "Patient_6"]


def generate_step2_artifacts(out_dir: str = "results", seed: int = 42):
    fig_dir = os.path.join(out_dir, "figures")
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    metrics_df = pd.read_csv(os.path.join(tab_dir, "run_metrics.csv"))
    cnn_df = metrics_df[(metrics_df["model_type"] == "cnn") & (metrics_df["seed"] == seed)].copy()
    cnn_df["Subject"] = pd.Categorical(cnn_df["subject"], categories=SUBJECTS, ordered=True)
    cnn_df = cnn_df.sort_values("Subject").reset_index(drop=True)

    # 1. Formatted Summary Table (Per-Subject + Macro Average)
    rows = []
    for _, r in cnn_df.iterrows():
        rows.append({
            "Subject": r["subject"],
            "Params": int(r["total_params"]),
            "Best_Epoch": int(r["best_epoch"]),
            "Train_Time_Sec": round(float(r["train_time_sec"]), 2),
            "Val_AUROC": round(float(r["val_best_auroc"]), 4),
            "Frozen_Thr": round(float(r["frozen_threshold"]), 4),
            "Test_Prevalence_Pct": round(float(r["test_ictal_prevalence_pct"]), 2),
            "Test_AUROC": round(float(r["test_auroc"]), 4),
            "Test_PR_AUC": round(float(r["test_pr_auc_ap"]), 4),
            "Test_Sensitivity_Pct": round(float(r["test_sensitivity_pct"]), 2),
            "Test_Specificity_Pct": round(float(r["test_specificity_pct"]), 2),
            "Test_F1_Pct": round(float(r["test_f1_pct"]), 2),
            "TN": int(r["test_tn"]),
            "FP": int(r["test_fp"]),
            "FN": int(r["test_fn"]),
            "TP": int(r["test_tp"]),
        })

    macro_row = {
        "Subject": "Macro Average",
        "Params": int(round(cnn_df["total_params"].mean())),
        "Best_Epoch": round(float(cnn_df["best_epoch"].mean()), 1),
        "Train_Time_Sec": round(float(cnn_df["train_time_sec"].mean()), 2),
        "Val_AUROC": round(float(cnn_df["val_best_auroc"].mean()), 4),
        "Frozen_Thr": round(float(cnn_df["frozen_threshold"].mean()), 4),
        "Test_Prevalence_Pct": round(float(cnn_df["test_ictal_prevalence_pct"].mean()), 2),
        "Test_AUROC": round(float(cnn_df["test_auroc"].mean()), 4),
        "Test_PR_AUC": round(float(cnn_df["test_pr_auc_ap"].mean()), 4),
        "Test_Sensitivity_Pct": round(float(cnn_df["test_sensitivity_pct"].mean()), 2),
        "Test_Specificity_Pct": round(float(cnn_df["test_specificity_pct"].mean()), 2),
        "Test_F1_Pct": round(float(cnn_df["test_f1_pct"].mean()), 2),
        "TN": int(cnn_df["test_tn"].sum()),
        "FP": int(cnn_df["test_fp"].sum()),
        "FN": int(cnn_df["test_fn"].sum()),
        "TP": int(cnn_df["test_tp"].sum()),
    }
    summary_table = pd.DataFrame(rows + [macro_row])
    table_path = os.path.join(tab_dir, "table2_cnn_summary.csv")
    summary_table.to_csv(table_path, index=False)
    print(f"Saved Step 2 summary table to: {table_path}")
    print(summary_table.to_string(index=False))

    # 2. Learning Curves Plot (2x4 grid: Top row = Train/Val Loss, Bottom row = Val AUROC & PR-AUC)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2), sharex=True)
    for col_i, subj in enumerate(SUBJECTS):
        run_id = f"{subj}_cnn_seed{seed}"
        ep_df = pd.read_csv(os.path.join(tab_dir, "epoch_logs", f"{run_id}_epochs.csv"))
        best_ep = int(cnn_df[cnn_df["subject"] == subj]["best_epoch"].iloc[0])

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

    fig.suptitle("Step 2: 1D Temporal CNN Baseline Learning Curves Across Subjects (Seed = 42)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    lc_path = os.path.join(fig_dir, "step2_cnn_learning_curves.png")
    plt.savefig(lc_path, dpi=200)
    plt.close(fig)
    print(f"Saved learning curves figure to: {lc_path}")

    # 3. Held-Out Test Confusion Matrices (1x4 grid)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0))
    for col_i, subj in enumerate(SUBJECTS):
        r = cnn_df[cnn_df["subject"] == subj].iloc[0]
        cm = np.array([[int(r["test_tn"]), int(r["test_fp"])],
                       [int(r["test_fn"]), int(r["test_tp"])]])
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        ax = axes[col_i]
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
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

    fig.suptitle("Step 2: 1D CNN Held-Out Test Confusion Matrices (Frozen Validation Thresholds)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    cm_path = os.path.join(fig_dir, "step2_cnn_confusion_matrices.png")
    plt.savefig(cm_path, dpi=200)
    plt.close(fig)
    print(f"Saved confusion matrices figure to: {cm_path}")


if __name__ == "__main__":
    generate_step2_artifacts()