import os
import sys
import json
import argparse
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.utils import get_environment_metadata
from src.train_eval import train_and_evaluate_run

DEFAULT_CFG = {
    "seed": 42,
    "batch_size": 32,
    "epochs": 30,
    "lr": 1e-3,
    "weight_decay": 1e-2,
    "dropout": 0.1,
    "cnn_base_width": 32,
    "d_model": 64,
    "num_heads": 4,
    "num_layers": 2,
    "num_tokens": 25,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", nargs="+", default=["Dog_1", "Patient_3", "Patient_4", "Patient_6"])
    parser.add_argument("--models", nargs="+", default=["cnn"], choices=["cnn", "transformer_main", "transformer_ablation_nopos"])
    parser.add_argument("--manifest", type=str, default="results/manifest.csv")
    parser.add_argument("--stats", type=str, default="results/preprocessing_stats.npz")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(os.path.join(args.out_dir, "tables", "epoch_logs"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "tables", "predictions"), exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    cfg = dict(DEFAULT_CFG)
    cfg["epochs"] = args.epochs
    cfg["seed"] = args.seed

    manifest_df = pd.read_csv(args.manifest)
    metrics_csv_path = os.path.join(args.out_dir, "tables", "run_metrics.csv")

    if os.path.exists(metrics_csv_path):
        existing_df = pd.read_csv(metrics_csv_path)
    else:
        existing_df = pd.DataFrame()

    new_rows = []
    for subj in args.subjects:
        for mtype in args.models:
            print(f"\n>>> Running {subj} | {mtype} (epochs={cfg['epochs']}, seed={cfg['seed']}) ...")
            res = train_and_evaluate_run(
                subject=subj,
                model_type=mtype,
                manifest_df=manifest_df,
                stats_npz_path=args.stats,
                out_dir=args.out_dir,
                ckpt_dir=args.ckpt_dir,
                cfg=cfg,
            )
            print(
                f"    Done in {res['train_time_sec']}s | Best Ep: {res['best_epoch']} | "
                f"Val AUROC: {res['val_best_auroc']:.4f} | Thr: {res['frozen_threshold']} | "
                f"Test AUROC: {res['test_auroc']:.4f} | Test PR-AUC: {res['test_pr_auc_ap']:.4f} | "
                f"Sens: {res['test_sensitivity_pct']}% | Spec: {res['test_specificity_pct']}% | F1: {res['test_f1_pct']}%"
            )
            new_rows.append(res)

    new_df = pd.DataFrame(new_rows)
    if len(existing_df) > 0:
        combined_df = pd.concat([existing_df[~existing_df["run_id"].isin(new_df["run_id"])], new_df], ignore_index=True)
    else:
        combined_df = new_df

    combined_df.to_csv(metrics_csv_path, index=False)

    master_json = {
        "environment": get_environment_metadata(),
        "hyperparameters": cfg,
        "timing_scope": "Wall-clock seconds across all training epochs including per-epoch validation evaluation; excludes disk loading and final held-out test evaluation.",
        "runs": combined_df.to_dict(orient="records"),
    }
    json_path = os.path.join(args.out_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(master_json, f, indent=2)

    print(f"\nUpdated {metrics_csv_path} and {json_path}")
    print("\n=== CURRENT RUN METRICS SUMMARY ===")
    cols_show = [
        "subject", "model_type", "total_params", "best_epoch", "train_time_sec",
        "val_best_auroc", "frozen_threshold", "test_auroc", "test_pr_auc_ap",
        "test_sensitivity_pct", "test_specificity_pct", "test_f1_pct"
    ]
    print(combined_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()