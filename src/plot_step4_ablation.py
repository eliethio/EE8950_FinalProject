import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUBJECTS = ["Dog_1", "Patient_3", "Patient_4", "Patient_6"]


def generate_step4_artifacts(out_dir: str = "results", seed: int = 42):
    fig_dir = os.path.join(out_dir, "figures")
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    metrics_df = pd.read_csv(os.path.join(tab_dir, "run_metrics.csv"))
    main_df = metrics_df[(metrics_df["model_type"] == "transformer_main") & (metrics_df["seed"] == seed)].copy()
    abl_df = metrics_df[(metrics_df["model_type"] == "transformer_ablation_nopos") & (metrics_df["seed"] == seed)].copy()
    cnn_df = metrics_df[(metrics_df["model_type"] == "cnn") & (metrics_df["seed"] == seed)].copy()

    main_map = {r["subject"]: r for _, r in main_df.iterrows()}
    abl_map = {r["subject"]: r for _, r in abl_df.iterrows()}
    cnn_map = {r["subject"]: r for _, r in cnn_df.iterrows()}

    # 1. Controlled Ablation Table (Main Transformer vs No-Pos-Encoding Ablation)
    rows = []
    for s in SUBJECTS:
        m = main_map[s]
        a = abl_map[s]
        rows.append({
            "Subject": s,
            "Main_Params": int(m["total_params"]),
            "Abl_Params": int(a["total_params"]),
            "Removed_Pos_Params": int(m["total_params"] - a["total_params"]),
            "Main_Best_Ep": int(m["best_epoch"]),
            "Abl_Best_Ep": int(a["best_epoch"]),
            "Abl_Time_Sec": round(float(a["train_time_sec"]), 2),
            "Main_Val_AUROC": round(float(m["val_best_auroc"]), 4),
            "Abl_Val_AUROC": round(float(a["val_best_auroc"]), 4),
            "Abl_Thr": round(float(a["frozen_threshold"]), 4),
            "Main_Test_AUROC": round(float(m["test_auroc"]), 4),
            "Abl_Test_AUROC": round(float(a["test_auroc"]), 4),
            "Delta_AUROC_Abl_vs_Main": round(float(a["test_auroc"] - m["test_auroc"]), 4),
            "Main_Test_PRAUC": round(float(m["test_pr_auc_ap"]), 4),
            "Abl_Test_PRAUC": round(float(a["test_pr_auc_ap"]), 4),
            "Delta_PRAUC_Abl_vs_Main": round(float(a["test_pr_auc_ap"] - m["test_pr_auc_ap"]), 4),
            "Abl_Sens_Pct": round(float(a["test_sensitivity_pct"]), 2),
            "Abl_Spec_Pct": round(float(a["test_specificity_pct"]), 2),
            "Main_F1_Pct": round(float(m["test_f1_pct"]), 2),
            "Abl_F1_Pct": round(float(a["test_f1_pct"]), 2),
            "Delta_F1_Abl_vs_Main": round(float(a["test_f1_pct"] - m["test_f1_pct"]), 2),
            "Abl_TN": int(a["test_tn"]),
            "Abl_FP": int(a["test_fp"]),
            "Abl_FN": int(a["test_fn"]),
            "Abl_TP": int(a["test_tp"]),
        })

    macro_row = {
        "Subject": "Macro Average",
        "Main_Params": int(round(main_df["total_params"].mean())),
        "Abl_Params": int(round(abl_df["total_params"].mean())),
        "Removed_Pos_Params": int(round((main_df["total_params"].mean() - abl_df["total_params"].mean()))),
        "Main_Best_Ep": round(float(main_df["best_epoch"].mean()), 1),
        "Abl_Best_Ep": round(float(abl_df["best_epoch"].mean()), 1),
        "Abl_Time_Sec": round(float(abl_df["train_time_sec"].mean()), 2),
        "Main_Val_AUROC": round(float(main_df["val_best_auroc"].mean()), 4),
        "Abl_Val_AUROC": round(float(abl_df["val_best_auroc"].mean()), 4),
        "Abl_Thr": round(float(abl_df["frozen_threshold"].mean()), 4),
        "Main_Test_AUROC": round(float(main_df["test_auroc"].mean()), 4),
        "Abl_Test_AUROC": round(float(abl_df["test_auroc"].mean()), 4),
        "Delta_AUROC_Abl_vs_Main": round(float(abl_df["test_auroc"].mean() - main_df["test_auroc"].mean()), 4),
        "Main_Test_PRAUC": round(float(main_df["test_pr_auc_ap"].mean()), 4),
        "Abl_Test_PRAUC": round(float(abl_df["test_pr_auc_ap"].mean()), 4),
        "Delta_PRAUC_Abl_vs_Main": round(float(abl_df["test_pr_auc_ap"].mean() - main_df["test_pr_auc_ap"].mean()), 4),
        "Abl_Sens_Pct": round(float(abl_df["test_sensitivity_pct"].mean()), 2),
        "Abl_Spec_Pct": round(float(abl_df["test_specificity_pct"].mean()), 2),
        "Main_F1_Pct": round(float(main_df["test_f1_pct"].mean()), 2),
        "Abl_F1_Pct": round(float(abl_df["test_f1_pct"].mean()), 2),
        "Delta_F1_Abl_vs_Main": round(float(abl_df["test_f1_pct"].mean() - main_df["test_f1_pct"].mean()), 2),
        "Abl_TN": int(abl_df["test_tn"].sum()),
        "Abl_FP": int(abl_df["test_fp"].sum()),
        "Abl_FN": int(abl_df["test_fn"].sum()),
        "Abl_TP": int(abl_df["test_tp"].sum()),
    }
    abl_table = pd.DataFrame(rows + [macro_row])
    abl_csv = os.path.join(tab_dir, "table4_ablation_summary.csv")
    abl_table.to_csv(abl_csv, index=False)
    print(f"Saved Step 4 ablation table to: {abl_csv}")
    print(abl_table.to_string(index=False))

    # 2. All-Models Master Comparison Table (12 runs + macro averages)
    master_rows = []
    for m_label, m_key in [
        ("1D CNN Baseline", "cnn"),
        ("Transformer (Main, w/ PosEnc)", "transformer_main"),
        ("Transformer (Ablation, No PosEnc)", "transformer_ablation_nopos"),
    ]:
        sub_df = metrics_df[(metrics_df["model_type"] == m_key) & (metrics_df["seed"] == seed)].copy()
        s_map = {r["subject"]: r for _, r in sub_df.iterrows()}
        for s in SUBJECTS:
            r = s_map[s]
            master_rows.append({
                "Model": m_label,
                "Subject": s,
                "Params": int(r["total_params"]),
                "Best_Epoch": int(r["best_epoch"]),
                "Train_Time_Sec": round(float(r["train_time_sec"]), 2),
                "Val_AUROC": round(float(r["val_best_auroc"]), 4),
                "Frozen_Thr": round(float(r["frozen_threshold"]), 4),
                "Test_Prev_Pct": round(float(r["test_ictal_prevalence_pct"]), 2),
                "Test_AUROC": round(float(r["test_auroc"]), 4),
                "Test_PR_AUC": round(float(r["test_pr_auc_ap"]), 4),
                "Test_Sens_Pct": round(float(r["test_sensitivity_pct"]), 2),
                "Test_Spec_Pct": round(float(r["test_specificity_pct"]), 2),
                "Test_F1_Pct": round(float(r["test_f1_pct"]), 2),
                "TN": int(r["test_tn"]),
                "FP": int(r["test_fp"]),
                "FN": int(r["test_fn"]),
                "TP": int(r["test_tp"]),
            })
        master_rows.append({
            "Model": m_label,
            "Subject": "Macro Average",
            "Params": int(round(sub_df["total_params"].mean())),
            "Best_Epoch": round(float(sub_df["best_epoch"].mean()), 1),
            "Train_Time_Sec": round(float(sub_df["train_time_sec"].mean()), 2),
            "Val_AUROC": round(float(sub_df["val_best_auroc"].mean()), 4),
            "Frozen_Thr": round(float(sub_df["frozen_threshold"].mean()), 4),
            "Test_Prev_Pct": round(float(sub_df["test_ictal_prevalence_pct"].mean()), 2),
            "Test_AUROC": round(float(sub_df["test_auroc"].mean()), 4),
            "Test_PR_AUC": round(float(sub_df["test_pr_auc_ap"].mean()), 4),
            "Test_Sens_Pct": round(float(sub_df["test_sensitivity_pct"].mean()), 2),
            "Test_Spec_Pct": round(float(sub_df["test_specificity_pct"].mean()), 2),
            "Test_F1_Pct": round(float(sub_df["test_f1_pct"].mean()), 2),
            "TN": int(sub_df["test_tn"].sum()),
            "FP": int(sub_df["test_fp"].sum()),
            "FN": int(sub_df["test_fn"].sum()),
            "TP": int(sub_df["test_tp"].sum()),
        })
    master_df = pd.DataFrame(master_rows)
    master_csv = os.path.join(tab_dir, "table4_all_models_comparison.csv")
    master_df.to_csv(master_csv, index=False)
    print(f"\nSaved Master 12-Run Comparison Table to: {master_csv}")

    # 3. Grouped Bar Comparison Plot Across All 3 Models (Test AUROC, PR-AUC, F1)
    x = np.arange(len(SUBJECTS) + 1)
    labels = SUBJECTS + ["Macro Avg"]
    width = 0.26

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    metric_specs = [
        ("test_auroc", "Held-Out Test AUROC", (0.0, 1.08), "{:.3f}"),
        ("test_pr_auc_ap", "Held-Out Test PR-AUC (AP)", (0.0, 1.08), "{:.3f}"),
        ("test_f1_pct", "Held-Out Test Binary F1 (%)", (0.0, 100.0), "{:.1f}"),
    ]

    for ax, (col, title, ylim, fmt) in zip(axes, metric_specs):
        v_cnn = [float(cnn_map[s][col]) for s in SUBJECTS] + [float(cnn_df[col].mean())]
        v_main = [float(main_map[s][col]) for s in SUBJECTS] + [float(main_df[col].mean())]
        v_abl = [float(abl_map[s][col]) for s in SUBJECTS] + [float(abl_df[col].mean())]

        b1 = ax.bar(x - width, v_cnn, width, label="1D CNN Baseline", color="#1f77b4")
        b2 = ax.bar(x, v_main, width, label="Transformer (Main)", color="#6a3d9a")
        b3 = ax.bar(x + width, v_abl, width, label="Transformer (No PosEnc)", color="#ff7f0e")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + (ylim[1] * 0.015), fmt.format(h),
                        ha="center", va="bottom", fontsize=7.2, rotation=90)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.3)
        if ax == axes[0]:
            ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.suptitle("Step 4: Cross-Model & Controlled Positional-Encoding Ablation Comparison (Held-Out Test)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    bar_path = os.path.join(fig_dir, "step4_model_ablation_comparison.png")
    plt.savefig(bar_path, dpi=200)
    plt.close(fig)
    print(f"Saved Step 4 comparison chart to: {bar_path}")

    # 4. Ablation Confusion Matrices (1x4 grid)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0))
    for col_i, subj in enumerate(SUBJECTS):
        r = abl_map[subj]
        cm = np.array([[int(r["test_tn"]), int(r["test_fp"])],
                       [int(r["test_fn"]), int(r["test_tp"])]])
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        ax = axes[col_i]
        ax.imshow(cm_norm, cmap="Oranges", vmin=0.0, vmax=1.0)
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

    fig.suptitle("Step 4: No-Positional-Encoding Ablation Held-Out Test Confusion Matrices", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    cm_path = os.path.join(fig_dir, "step4_ablation_confusion_matrices.png")
    plt.savefig(cm_path, dpi=200)
    plt.close(fig)
    print(f"Saved Step 4 ablation confusion matrices to: {cm_path}")


if __name__ == "__main__":
    generate_step4_artifacts()