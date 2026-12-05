import os
import re
import glob
import argparse
import scipy.io as sio
import numpy as np
import pandas as pd

SUBJECTS = ["Dog_1", "Patient_3", "Patient_4", "Patient_6"]


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def inspect_mat_file(filepath):
    mat = sio.loadmat(filepath, squeeze_me=True, struct_as_record=False)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    info = {"keys": keys}
    for k in keys:
        obj = mat[k]
        if hasattr(obj, "_fieldnames"):
            info["struct_fields"] = obj._fieldnames
            data = getattr(obj, "data", None)
            freq = getattr(obj, "freq", None)
            latency = getattr(obj, "latency", None)
            channels = getattr(obj, "channels", None)
            info["shape"] = tuple(data.shape) if hasattr(data, "shape") else None
            info["dtype"] = str(data.dtype) if hasattr(data, "dtype") else None
            info["freq"] = float(freq) if freq is not None else None
            info["latency"] = float(latency) if latency is not None else None
            info["n_channels_meta"] = len(channels) if hasattr(channels, "__len__") and not isinstance(channels, str) else None
        elif isinstance(obj, np.ndarray):
            info[f"{k}_shape"] = tuple(obj.shape)
            info[f"{k}_dtype"] = str(obj.dtype)
        else:
            info[k] = obj
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/content/drive/MyDrive/MSDS/EE8950/Data")
    args = parser.parse_args()
    data_dir = args.data_dir

    print(f"=== 1. DATA DIRECTORY CONTENTS ({data_dir}) ===")
    if not os.path.exists(data_dir):
        print(f"ERROR: Directory not found: {data_dir}")
        return

    for root, dirs, files in os.walk(data_dir):
        dirs.sort(key=natural_sort_key)
        rel = os.path.relpath(root, data_dir)
        mat_files = [f for f in files if f.endswith(".mat")]
        other_files = [f for f in files if not f.endswith(".mat")]
        print(f"[{rel}] -> {len(mat_files)} .mat files | other files: {other_files}")

    print("\n=== 2. SAMPLE .MAT STRUCTURE PER SUBJECT & SEGMENT TYPE ===")
    for subj in SUBJECTS:
        subj_files = sorted(
            glob.glob(os.path.join(data_dir, "**", f"*{subj}*.mat"), recursive=True),
            key=natural_sort_key
        )
        print(f"\n--- {subj} (Total .mat found: {len(subj_files)}) ---")
        if not subj_files:
            print("  WARNING: No .mat files found for this subject!")
            continue

        by_type = {}
        for f in subj_files:
            base = os.path.basename(f)
            m = re.match(r"^(.+?)_(\d+)\.mat$", base)
            prefix = m.group(1) if m else "unknown"
            by_type.setdefault(prefix, []).append(f)

        for prefix, flist in sorted(by_type.items()):
            sample_info = inspect_mat_file(flist[0])
            print(f"  Prefix '{prefix}': {len(flist)} files | Sample ({os.path.basename(flist[0])}): {sample_info}")
            if "ictal" in prefix and "interictal" not in prefix:
                latencies = []
                for f in flist:
                    inf = inspect_mat_file(f)
                    idx = int(re.search(r"_(\d+)\.mat$", os.path.basename(f)).group(1))
                    latencies.append((idx, inf.get("latency")))
                print(f"    Ictal (idx, latency) sequence: {latencies}")

    print("\n=== 3. LABEL / CSV / TXT FILES IN DATA_DIR ===")
    for root, _, files in os.walk(data_dir):
        for f in sorted(files):
            if f.endswith((".csv", ".txt", ".tsv", ".xlsx", ".json")):
                fpath = os.path.join(root, f)
                print(f"\nFile: {fpath}")
                try:
                    df = pd.read_csv(fpath)
                    print(f"  Shape: {df.shape} | Columns: {list(df.columns)}")
                    print(df.head(5).to_string(index=False))
                except Exception as e:
                    print(f"  Could not parse as CSV: {e}")


if __name__ == "__main__":
    main()