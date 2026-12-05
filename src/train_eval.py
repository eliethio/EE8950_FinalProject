import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

from src.utils import seed_everything, seed_worker, get_device, count_parameters, get_environment_metadata, Timer
from src.dataset import EEGClipDataset
from src.models_cnn import TemporalCNNBaseline
from src.models_transformer import EEGTransformerClassifier


def build_model(model_type: str, in_channels: int, seq_len: int, cfg: dict) -> nn.Module:
    if model_type == "cnn":
        return TemporalCNNBaseline(
            in_channels=in_channels,
            seq_len=seq_len,
            base_width=cfg["cnn_base_width"],
            dropout=cfg["dropout"],
        )
    elif model_type == "transformer_main":
        return EEGTransformerClassifier(
            in_channels=in_channels,
            seq_len=seq_len,
            d_model=cfg["d_model"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            num_tokens=cfg["num_tokens"],
            dropout=cfg["dropout"],
            use_pos_embed=True,
        )
    elif model_type == "transformer_ablation_nopos":
        return EEGTransformerClassifier(
            in_channels=in_channels,
            seq_len=seq_len,
            d_model=cfg["d_model"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            num_tokens=cfg["num_tokens"],
            dropout=cfg["dropout"],
            use_pos_embed=False,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


@torch.no_grad()
def predict_dataset(model: nn.Module, loader: DataLoader, device: torch.device, loss_fn=None):
    model.eval()
    all_logits = []
    all_targets = []
    total_loss = 0.0
    total_n = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        if loss_fn is not None:
            loss = loss_fn(logits, y)
            total_loss += float(loss.item()) * len(y)
            total_n += len(y)
        all_logits.append(logits.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0).astype(int)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -50.0, 50.0)))
    avg_loss = (total_loss / total_n) if total_n > 0 else np.nan
    return probs_np, targets_np, avg_loss


def select_validation_threshold(val_probs: np.ndarray, val_targets: np.ndarray) -> tuple[float, float]:
    """Select threshold maximizing validation binary F1; break ties closest to 0.50."""
    candidates = np.linspace(0.05, 0.95, 181)
    best_thr = 0.50
    best_f1 = -1.0
    for thr in candidates:
        preds = (val_probs >= thr).astype(int)
        tp = int(((preds == 1) & (val_targets == 1)).sum())
        fp = int(((preds == 1) & (val_targets == 0)).sum())
        fn = int(((preds == 0) & (val_targets == 1)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and abs(thr - 0.50) < abs(best_thr - 0.50)):
            best_f1 = f1
            best_thr = float(round(thr, 4))
    return best_thr, best_f1


def compute_binary_metrics(probs: np.ndarray, targets: np.ndarray, threshold: float) -> dict:
    auroc = float(roc_auc_score(targets, probs))
    pr_auc = float(average_precision_score(targets, probs))
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()

    sens = 100.0 * tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = 100.0 * tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_denom = 2 * tp + fp + fn
    f1 = 100.0 * (2 * tp) / f1_denom if f1_denom > 0 else 0.0
    prevalence = 100.0 * float(targets.mean())

    return {
        "auroc": round(auroc, 4),
        "pr_auc_ap": round(pr_auc, 4),
        "sensitivity_pct": round(sens, 2),
        "specificity_pct": round(spec, 2),
        "f1_pct": round(f1, 2),
        "prevalence_pct": round(prevalence, 2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train_and_evaluate_run(
    subject: str,
    model_type: str,
    manifest_df: pd.DataFrame,
    stats_npz_path: str,
    out_dir: str,
    ckpt_dir: str,
    cfg: dict,
) -> dict:
    seed = int(cfg["seed"])
    seed_everything(seed)
    device = get_device()
    run_id = f"{subject}_{model_type}_seed{seed}"

    train_ds = EEGClipDataset(manifest_df, subject, "train", stats_npz_path)
    val_ds = EEGClipDataset(manifest_df, subject, "val", stats_npz_path)
    test_ds = EEGClipDataset(manifest_df, subject, "test", stats_npz_path)

    in_channels = int(train_ds.X.shape[1])
    seq_len = int(train_ds.X.shape[2])

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    model = build_model(model_type, in_channels, seq_len, cfg).to(device)
    param_info = count_parameters(model)

    n_pos = float((train_ds.labels == 1).sum())
    n_neg = float((train_ds.labels == 0).sum())
    pos_weight_val = n_neg / max(n_pos, 1.0)
    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    train_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    val_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-5)

    best_val_auroc = -1.0
    best_epoch = 0
    best_ckpt_path = os.path.join(ckpt_dir, f"{run_id}_best.pt")
    epoch_records = []

    # Wall-clock training scope: includes training updates + per-epoch validation evaluation;
    # excludes dataset loading from disk and final held-out test evaluation.
    with Timer() as train_timer:
        for epoch in range(1, cfg["epochs"] + 1):
            ep_timer = Timer()
            with ep_timer:
                model.train()
                running_loss = 0.0
                n_seen = 0
                for x_b, y_b in train_loader:
                    x_b = x_b.to(device)
                    y_b = y_b.to(device)
                    optimizer.zero_grad()
                    logits = model(x_b)
                    loss = train_loss_fn(logits, y_b)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    running_loss += float(loss.item()) * len(y_b)
                    n_seen += len(y_b)

                scheduler.step()
                train_loss = running_loss / max(n_seen, 1)
                val_probs, val_targets, val_loss = predict_dataset(model, val_loader, device, val_loss_fn)
                val_auroc = float(roc_auc_score(val_targets, val_probs))
                val_pr_auc = float(average_precision_score(val_targets, val_probs))

                # Strictly break ties by earlier epoch
                if val_auroc > best_val_auroc + 1e-12:
                    best_val_auroc = val_auroc
                    best_epoch = epoch
                    torch.save(model.state_dict(), best_ckpt_path)

            epoch_records.append({
                "run_id": run_id,
                "subject": subject,
                "model_type": model_type,
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_auroc": round(val_auroc, 6),
                "val_pr_auc": round(val_pr_auc, 6),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
                "epoch_time_sec": round(ep_timer.elapsed, 4),
            })

    total_train_time_sec = round(train_timer.elapsed, 3)

    # Save per-epoch log CSV
    ep_df = pd.DataFrame(epoch_records)
    ep_log_path = os.path.join(out_dir, "tables", "epoch_logs", f"{run_id}_epochs.csv")
    ep_df.to_csv(ep_log_path, index=False)

    # Load best validation checkpoint and freeze threshold on validation set ONLY
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    best_val_probs, best_val_targets, _ = predict_dataset(model, val_loader, device)
    best_val_pr_auc = float(average_precision_score(best_val_targets, best_val_probs))
    frozen_threshold, val_best_f1 = select_validation_threshold(best_val_probs, best_val_targets)

    # Evaluate once on frozen held-out official test set
    test_probs, test_targets, _ = predict_dataset(model, test_loader, device)
    test_metrics = compute_binary_metrics(test_probs, test_targets, frozen_threshold)

    # Save held-out predictions with required columns:
    # subject, file/group ID, true label, score, threshold, run ID
    pred_df = pd.DataFrame({
        "subject": subject,
        "file_id": test_ds.file_ids,
        "source_group": test_ds.source_groups,
        "true_label": test_targets,
        "score": np.round(test_probs, 6),
        "threshold": frozen_threshold,
        "pred_label": (test_probs >= frozen_threshold).astype(int),
        "run_id": run_id,
    })
    pred_path = os.path.join(out_dir, "tables", "predictions", f"{run_id}_test_preds.csv")
    pred_df.to_csv(pred_path, index=False)

    summary = {
        "run_id": run_id,
        "subject": subject,
        "model_type": model_type,
        "seed": seed,
        "in_channels": in_channels,
        "seq_len": seq_len,
        "total_params": param_info["total_params"],
        "trainable_params": param_info["trainable_params"],
        "epochs_completed": int(cfg["epochs"]),
        "best_epoch": int(best_epoch),
        "train_time_sec": total_train_time_sec,
        "pos_weight": round(pos_weight_val, 4),
        "val_best_auroc": round(best_val_auroc, 4),
        "val_best_pr_auc": round(best_val_pr_auc, 4),
        "val_best_f1_pct": round(val_best_f1 * 100.0, 2),
        "frozen_threshold": frozen_threshold,
        "test_auroc": test_metrics["auroc"],
        "test_pr_auc_ap": test_metrics["pr_auc_ap"],
        "test_sensitivity_pct": test_metrics["sensitivity_pct"],
        "test_specificity_pct": test_metrics["specificity_pct"],
        "test_f1_pct": test_metrics["f1_pct"],
        "test_ictal_prevalence_pct": test_metrics["prevalence_pct"],
        "test_tn": test_metrics["tn"],
        "test_fp": test_metrics["fp"],
        "test_fn": test_metrics["fn"],
        "test_tp": test_metrics["tp"],
    }
    return summary