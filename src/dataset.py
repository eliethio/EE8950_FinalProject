import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from torch.utils.data import Dataset


class EEGClipDataset(Dataset):
    """Loads 1-second iEEG clips and applies frozen training-only per-channel z-score normalization."""
    def __init__(self, manifest_df: pd.DataFrame, subject: str, split: str, stats_npz_path: str):
        sub = manifest_df[
            (~manifest_df["excluded"]) &
            (manifest_df["subject"] == subject) &
            (manifest_df["split"] == split)
        ].reset_index(drop=True)

        self.df = sub
        self.filepaths = sub["filepath"].tolist()
        self.labels = sub["label"].values.astype(np.float32)
        self.file_ids = sub["file_id"].tolist()
        self.source_groups = sub["source_group"].tolist()

        stats = np.load(stats_npz_path)
        self.mean = stats[f"{subject}_mean"].astype(np.float32)  # (C, 1)
        self.std = stats[f"{subject}_std"].astype(np.float32)    # (C, 1)

        clips = []
        for p in self.filepaths:
            raw = sio.loadmat(p)["data"].astype(np.float32)
            normed = (raw - self.mean) / self.std
            clips.append(normed)
        self.X = np.stack(clips, axis=0)  # (N, C, T)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.X[idx]), torch.tensor(self.labels[idx], dtype=torch.float32)