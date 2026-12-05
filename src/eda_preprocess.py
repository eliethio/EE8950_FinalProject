import os
import gc
import argparse
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUBJECTS = ["Dog_1", "Patient_3", "Patient_4", "Patient_6"]
EPS = 1e-6


def load_clip(filepath: str) -> np.ndarray:
    mat = sio.loadmat(filepath)
    return mat["data"].astype(np.float32)


def get_channel_names(filepath: str, n_channels: int) -> list:
    mat = sio.loadmat(filepath, squeeze_me=True, struct_as_record=False)
    ch_obj = mat.get("channels", None)
    if hasattr(ch_obj, "_fieldnames") and len(ch_obj._fieldnames) == n_channels:
        return [f.replace("X.", "").rstrip(".") for f in ch_obj._fieldnames]
    return [f"Ch_{i+1:02d}" for i in range(n_channels)]


def compute_streaming_stats_and_psd(filepaths: list, fs: float, n_ch: int, n_samp: int, chunk_size: int = 256):
    """Compute exact channel sums/sq-sums, signal metrics, and Welch PSDs in low-RAM chunks."""
    nperseg = min(256, n_samp)
    ch_sum = np.zeros((n_ch,), dtype=np.float64)
    ch_sq_sum = np.zeros((n_ch,), dtype=np.float64)
    total_samples = 0

    clip_rms_list = []
    clip_ptp_list = []
    clip_ll_list = []
    psd_db_list = []
    freqs = None

    for start in range(0, len(filepaths), chunk_size):
        batch_paths = filepaths[start:start + chunk_size]
        batch = np.stack([load_clip(p) for p in batch_paths], axis=0)  # (B, C, T)
        b_f64 = batch.astype(np.float64)
        ch_sum += b_f64.sum(axis=(0, 2))
        ch_sq_sum += (b_f64 ** 2).sum(axis=(0, 2))
        total_samples += batch.shape[0] * batch.shape[2]

        clip_rms_list.extend(np.sqrt(np.mean(b_f64 ** 2, axis=(1, 2))).tolist())
        clip_ptp_list.extend(np.mean(np.ptp(b_f64, axis=-1), axis=1).tolist())
        clip_ll_list.extend(np.mean(np.sum(np.abs(np.diff(b_f64, axis=-1)), axis=-1), axis=1).tolist())

        freqs, psd_batch = signal.welch(batch, fs=fs, nperseg=nperseg, axis=-1)
        psd_ch_mean = psd_batch.mean(axis=1)  # (B, F)
        psd_db_list.append(10.0 * np.log10(np.maximum(psd_ch_mean, 1e-12)))

    psd_db_all = np.concatenate(psd_db_list, axis=0)
    return {
        "ch_sum": ch_sum,
        "ch_sq_sum": ch_sq_sum,
        "total_samples": total_samples,
        "clip_rms": np.array(clip_rms_list),
        "clip_ptp": np.array(clip_ptp_list),
        "clip_ll": np.array(clip_ll_list),
        "freqs": freqs,
        "psd_db": psd_db_all,
    }


def run_eda_and_fit_preprocessing(manifest_path: str, out_dir: str):
    fig_dir = os.path.join(out_dir, "figures")
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    df = pd.read_csv(manifest_path)
    active_df = df[~df["excluded"]].copy()

    stats_archive = {}
    eda_rows = []

    for subj in SUBJECTS:
        sdf = active_df[active_df["subject"] == subj]
        train_df = sdf[sdf["split"] == "train"]
        fs = float(train_df["fs"].iloc[0])
        n_ch = int(train_df["channels"].iloc[0])
        n_samp = int(train_df["samples"].iloc[0])

        ic_paths = train_df[train_df["label"] == 1]["filepath"].tolist()
        ii_paths = train_df[train_df["label"] == 0]["filepath"].tolist()
        ch_names = get_channel_names(ic_paths[0], n_ch)

        ic_res = compute_streaming_stats_and_psd(ic_paths, fs, n_ch, n_samp)
        ii_res = compute_streaming_stats_and_psd(ii_paths, fs, n_ch, n_samp)

        # Exact channel-wise mean & std across all training clips
        tot_n = ic_res["total_samples"] + ii_res["total_samples"]
        ch_mean = (ic_res["ch_sum"] + ii_res["ch_sum"]) / tot_n
        ch_var = ((ic_res["ch_sq_sum"] + ii_res["ch_sq_sum"]) / tot_n) - (ch_mean ** 2)
        ch_std = np.maximum(np.sqrt(np.maximum(ch_var, 0.0)), EPS)

        stats_archive[f"{subj}_mean"] = ch_mean.astype(np.float32)[:, None]  # (C, 1)
        stats_archive[f"{subj}_std"] = ch_std.astype(np.float32)[:, None]    # (C, 1)
        stats_archive[f"{subj}_fs"] = np.array([fs], dtype=np.float32)

        pos_weight = float(len(ii_paths) / len(ic_paths))
        eda_rows.append({
            "Subject": subj,
            "Fs_Hz": int(round(fs)),
            "Channels": n_ch,
            "Samples_Per_Clip": n_samp,
            "Duration_Sec": round(n_samp / fs, 3),
            "Train_Ictal_Clips": len(ic_paths),
            "Train_Interictal_Clips": len(ii_paths),
            "Train_Pos_Weight": round(pos_weight, 3),
            "Train_Ictal_RMS": round(float(np.mean(ic_res["clip_rms"])), 2),
            "Train_Interictal_RMS": round(float(np.mean(ii_res["clip_rms"])), 2),
            "Train_Ictal_Mean_PtP": round(float(np.mean(ic_res["clip_ptp"])), 2),
            "Train_Interictal_Mean_PtP": round(float(np.mean(ii_res["clip_ptp"])), 2),
            "Train_Ictal_LineLength": round(float(np.mean(ic_res["clip_ll"])), 1),
            "Train_Interictal_LineLength": round(float(np.mean(ii_res["clip_ll"])), 1),
        })

        # --- PLOT 1: Comparable-Scale Multichannel Traces (Training-Only) ---
        disp_idx = np.linspace(0, n_ch - 1, min(8, n_ch), dtype=int)
        ex_ic = load_clip(ic_paths[int(np.argsort(ic_res["clip_rms"])[len(ic_paths) // 2])])
        ex_ii = load_clip(ii_paths[int(np.argsort(ii_res["clip_rms"])[len(ii_paths) // 2])])

        t = np.arange(n_samp) / fs
        shared_scale = float(np.percentile(np.abs(np.concatenate([ex_ic[disp_idx], ex_ii[disp_idx]], axis=-1)), 99))
        offset_step = max(2.5 * shared_scale, 1.0)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
        for ax, clip, title_cls, color in [
            (axes[0], ex_ii, "Interictal (y = 0, Train)", "#1f77b4"),
            (axes[1], ex_ic, "Ictal / Seizure (y = 1, Train)", "#d62728"),
        ]:
            for row_i, ch_i in enumerate(disp_idx):
                trace = clip[ch_i] - np.mean(clip[ch_i])
                ax.plot(t, trace + row_i * offset_step, linewidth=0.85, color=color)
            ax.set_title(f"{subj} — {title_cls}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Time (seconds)", fontsize=10)
            ax.grid(True, alpha=0.25)
            ax.set_xlim(0, n_samp / fs)

        axes[0].set_yticks([i * offset_step for i in range(len(disp_idx))])
        axes[0].set_yticklabels([ch_names[i] for i in disp_idx], fontsize=8.5)
        axes[0].set_ylabel(f"Channels (offset = {offset_step:.1f} recorded units)", fontsize=10)
        fig.suptitle(
            f"{subj} Training-Only Multichannel iEEG Traces (Fs = {int(round(fs))} Hz, C = {n_ch}, Shared Scale)",
            fontsize=12, fontweight="bold"
        )
        plt.tight_layout()
        trace_path = os.path.join(fig_dir, f"eda_traces_{subj}.png")
        plt.savefig(trace_path, dpi=200)
        plt.close(fig)

        # --- PLOT 2: Training-Only Welch Power Spectral Density (PSD) ---
        freqs = ic_res["freqs"]
        ic_med, ic_q25, ic_q75 = np.percentile(ic_res["psd_db"], [50, 25, 75], axis=0)
        ii_med, ii_q25, ii_q75 = np.percentile(ii_res["psd_db"], [50, 25, 75], axis=0)

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(freqs, ii_med, label=f"Interictal (n={len(ii_paths)})", color="#1f77b4", linewidth=1.8)
        ax.fill_between(freqs, ii_q25, ii_q75, color="#1f77b4", alpha=0.2)
        ax.plot(freqs, ic_med, label=f"Ictal (n={len(ic_paths)})", color="#d62728", linewidth=1.8)
        ax.fill_between(freqs, ic_q25, ic_q75, color="#d62728", alpha=0.2)

        ax.set_title(f"{subj} — Training-Only Welch PSD (Median & IQR Across Clips)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Frequency (Hz)", fontsize=10)
        ax.set_ylabel("Power Spectral Density (dB/Hz, recorded units²)", fontsize=10)
        ax.set_xlim(0, min(250.0, fs / 2.0))
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", frameon=True)
        plt.tight_layout()
        psd_path = os.path.join(fig_dir, f"eda_psd_{subj}.png")
        plt.savefig(psd_path, dpi=200)
        plt.close(fig)

        print(f"Completed EDA & frozen stats for {subj} -> saved {trace_path} and {psd_path}")
        gc.collect()

    npz_path = os.path.join(out_dir, "preprocessing_stats.npz")
    np.savez(npz_path, **stats_archive)

    eda_df = pd.DataFrame(eda_rows)
    eda_csv_path = os.path.join(tab_dir, "table1b_eda_stats.csv")
    eda_df.to_csv(eda_csv_path, index=False)

    print(f"\nSaved frozen training normalization stats to: {npz_path}")
    print(f"Saved EDA summary table to: {eda_csv_path}\n")
    print("=== TABLE 1B: TRAINING-ONLY SIGNAL & PREPROCESSING STATISTICS ===")
    print(eda_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="results/manifest.csv")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()
    run_eda_and_fit_preprocessing(args.manifest, args.out_dir)