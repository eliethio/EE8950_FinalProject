import os
import re
import glob
import hashlib
import argparse
import numpy as np
import pandas as pd
import scipy.io as sio

SUBJECTS = ["Dog_1", "Patient_3", "Patient_4", "Patient_6"]


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)]


def array_md5(arr: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_answer_key(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df["clip"] = df["clip"].astype(str).str.strip()
    return df


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def audit_and_split(data_dir: str, out_dir: str, split_seed: int = 42, interictal_block_size: int = 60):
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    answer_key_path = os.path.join(data_dir, "SzDetectionAnswerKey.csv")
    ak_df = load_answer_key(answer_key_path)

    ak_map = dict(zip(ak_df["clip"], ak_df["seizure"]))
    ak_early_map = dict(zip(ak_df["clip"], ak_df["early"]))

    rng = np.random.default_rng(split_seed)
    all_records = []
    summary_rows = []
    exclusion_rows = []

    for subj in SUBJECTS:
        print(f"Processing {subj}...")
        subj_dir = os.path.join(data_dir, subj)
        mat_files = sorted(glob.glob(os.path.join(subj_dir, "*.mat")), key=natural_sort_key)

        ictal_files = []
        interictal_files = []
        test_files = []

        for f in mat_files:
            base = os.path.basename(f)
            if f"{subj}_ictal_segment_" in base:
                ictal_files.append(f)
            elif f"{subj}_interictal_segment_" in base:
                interictal_files.append(f)
            elif f"{subj}_test_segment_" in base:
                test_files.append(f)
            else:
                raise ValueError(f"Unexpected filename format: {base}")

        # 1. Process Official Test clips first to identify any MD5 hashes present in official test
        test_records = []
        official_test_md5s = set()
        for f in test_files:
            base = os.path.basename(f)
            seg_num = int(re.search(r"_(\d+)\.mat$", base).group(1))
            if base not in ak_map:
                raise KeyError(f"Test clip {base} missing from SzDetectionAnswerKey.csv!")
            raw_sz = int(ak_map[base])
            if raw_sz not in (1, -1):
                raise ValueError(f"Unexpected seizure label {raw_sz} for {base}")
            label = 1 if raw_sz == 1 else 0
            early_val = int(ak_early_map[base])

            mat = sio.loadmat(f)
            data = mat["data"]
            freq = float(np.squeeze(mat["freq"]))
            has_nan = bool(np.isnan(data).any() or np.isinf(data).any())
            h = array_md5(data)
            official_test_md5s.add(h)

            test_records.append({
                "subject": subj,
                "file_id": base,
                "filepath": f,
                "seg_num": seg_num,
                "origin": "official_test",
                "label": label,
                "class_name": "ictal" if label == 1 else "interictal",
                "early": early_val,
                "latency": np.nan,
                "raw_group": f"{subj}_official_test_clip_{seg_num:04d}",
                "source_group": f"{subj}_official_test_clip_{seg_num:04d}",
                "fs": freq,
                "channels": int(data.shape[0]),
                "samples": int(data.shape[1]),
                "has_nan_inf": has_nan,
                "md5": h,
                "split": "test",
                "excluded": False,
                "exclusion_reason": "",
            })

        # 2. Process Ictal clips & reconstruct seizure events via latency resets
        ictal_records = []
        event_idx = 0
        prev_latency = None
        for f in ictal_files:
            base = os.path.basename(f)
            seg_num = int(re.search(r"_(\d+)\.mat$", base).group(1))
            mat = sio.loadmat(f)
            data = mat["data"]
            freq = float(np.squeeze(mat["freq"]))
            latency = float(np.squeeze(mat["latency"]))

            if prev_latency is None or latency == 0.0 or latency < prev_latency:
                event_idx += 1
            prev_latency = latency

            has_nan = bool(np.isnan(data).any() or np.isinf(data).any())
            ictal_records.append({
                "subject": subj,
                "file_id": base,
                "filepath": f,
                "seg_num": seg_num,
                "origin": "train_pool",
                "label": 1,
                "class_name": "ictal",
                "early": int(latency < 15.0),
                "latency": latency,
                "raw_group": f"{subj}_seizure_{event_idx:02d}",
                "fs": freq,
                "channels": int(data.shape[0]),
                "samples": int(data.shape[1]),
                "has_nan_inf": has_nan,
                "md5": array_md5(data),
            })

        # 3. Process Interictal clips & group into contiguous blocks + merge MD5-linked blocks via Union-Find
        interictal_records = []
        for idx, f in enumerate(interictal_files):
            base = os.path.basename(f)
            seg_num = int(re.search(r"_(\d+)\.mat$", base).group(1))
            mat = sio.loadmat(f)
            data = mat["data"]
            freq = float(np.squeeze(mat["freq"]))
            block_idx = (idx // interictal_block_size) + 1
            has_nan = bool(np.isnan(data).any() or np.isinf(data).any())

            interictal_records.append({
                "subject": subj,
                "file_id": base,
                "filepath": f,
                "seg_num": seg_num,
                "origin": "train_pool",
                "label": 0,
                "class_name": "interictal",
                "early": 0,
                "latency": np.nan,
                "raw_group": f"{subj}_interictal_block_{block_idx:03d}",
                "fs": freq,
                "channels": int(data.shape[0]),
                "samples": int(data.shape[1]),
                "has_nan_inf": has_nan,
                "md5": array_md5(data),
            })

        # Merge any train_pool groups sharing identical MD5 hashes so shared recordings stay together
        train_pool = ictal_records + interictal_records
        uf = UnionFind([r["raw_group"] for r in train_pool])
        md5_to_groups = {}
        for r in train_pool:
            md5_to_groups.setdefault(r["md5"], []).append(r["raw_group"])
        for h, grps in md5_to_groups.items():
            for g in grps[1:]:
                uf.union(grps[0], g)

        root_map = {}
        sz_counter, ii_counter = 0, 0
        for r in train_pool:
            root = uf.find(r["raw_group"])
            if root not in root_map:
                if r["label"] == 1:
                    sz_counter += 1
                    root_map[root] = f"{subj}_seizure_{sz_counter:02d}"
                else:
                    ii_counter += 1
                    root_map[root] = f"{subj}_interictal_group_{ii_counter:03d}"
            r["source_group"] = root_map[root]

        # 4. Group-disjoint Train / Validation split (seed 42)
        seizure_groups = sorted(list({r["source_group"] for r in ictal_records}))
        n_sz = len(seizure_groups)
        n_val_sz = max(1, int(round(0.25 * n_sz))) if n_sz > 2 else 1
        val_sz_groups = set(rng.choice(seizure_groups, size=n_val_sz, replace=False))

        ii_groups = sorted(list({r["source_group"] for r in interictal_records}))
        n_ii = len(ii_groups)
        n_val_ii = max(1, int(round(0.20 * n_ii)))
        val_ii_groups = set(rng.choice(ii_groups, size=n_val_ii, replace=False))

        seen_md5 = set()
        n_dup_train_excluded = 0
        n_test_overlap_excluded = 0
        for r in train_pool:
            r["split"] = "val" if (r["source_group"] in val_sz_groups or r["source_group"] in val_ii_groups) else "train"
            if r["md5"] in official_test_md5s:
                r["excluded"] = True
                r["exclusion_reason"] = "exact_duplicate_of_official_test_clip"
                n_test_overlap_excluded += 1
            elif r["md5"] in seen_md5:
                r["excluded"] = True
                r["exclusion_reason"] = "exact_duplicate_waveform_in_train_pool"
                n_dup_train_excluded += 1
            else:
                seen_md5.add(r["md5"])
                r["excluded"] = False
                r["exclusion_reason"] = ""

        subj_all = train_pool + test_records
        all_records.extend(subj_all)

        exclusion_rows.append({
            "Subject": subj,
            "Raw_Total_Clips": len(subj_all),
            "Excluded_TrainPool_Duplicates": n_dup_train_excluded,
            "Excluded_OfficialTest_Overlaps": n_test_overlap_excluded,
            "Active_Total_Clips": len([r for r in subj_all if not r["excluded"]]),
        })

        active_df = pd.DataFrame([r for r in subj_all if not r["excluded"]])
        total_active = len(active_df)
        for part in ["train", "val", "test"]:
            part_df = active_df[active_df["split"] == part]
            n_ic = int((part_df["label"] == 1).sum())
            n_ii_c = int((part_df["label"] == 0).sum())
            n_sz_g = int(part_df[part_df["label"] == 1]["source_group"].nunique()) if part != "test" else np.nan
            n_ii_g = int(part_df[part_df["label"] == 0]["source_group"].nunique()) if part != "test" else np.nan
            summary_rows.append({
                "Subject": subj,
                "Partition": part.capitalize(),
                "Ictal_Clips": n_ic,
                "Interictal_Clips": n_ii_c,
                "Total_Clips": len(part_df),
                "Split_Pct": round(100.0 * len(part_df) / total_active, 2),
                "Ictal_Prevalence_Pct": round(100.0 * n_ic / len(part_df), 2),
                "Seizure_Events": n_sz_g,
                "Interictal_Groups": n_ii_g,
            })

    manifest_df = pd.DataFrame(all_records)
    summary_df = pd.DataFrame(summary_rows)
    excl_df = pd.DataFrame(exclusion_rows)

    # === STRICT LEAKAGE & INTEGRITY ASSERTIONS ===
    print("\n=== RUNNING LEAKAGE & INTEGRITY VERIFICATION ===")
    assert manifest_df["file_id"].is_unique, "Duplicate file_ids found!"
    assert not manifest_df["has_nan_inf"].any(), "NaN or Inf values detected in raw EEG!"

    active_manifest = manifest_df[~manifest_df["excluded"]]
    for subj in SUBJECTS:
        sdf = active_manifest[active_manifest["subject"] == subj]
        groups_by_split = {s: set(sdf[sdf["split"] == s]["source_group"]) for s in ["train", "val", "test"]}
        assert groups_by_split["train"].isdisjoint(groups_by_split["val"]), f"{subj}: Train/Val group overlap!"
        assert groups_by_split["train"].isdisjoint(groups_by_split["test"]), f"{subj}: Train/Test group overlap!"
        assert groups_by_split["val"].isdisjoint(groups_by_split["test"]), f"{subj}: Val/Test group overlap!"

        for s in ["train", "val", "test"]:
            classes = set(sdf[sdf["split"] == s]["label"])
            assert classes == {0, 1}, f"{subj} {s} missing a class! Found: {classes}"

        md5_train = set(sdf[sdf["split"] == "train"]["md5"])
        md5_val = set(sdf[sdf["split"] == "val"]["md5"])
        md5_test = set(sdf[sdf["split"] == "test"]["md5"])
        dup_tv = len(md5_train & md5_val)
        dup_tt = len(md5_train & md5_test)
        dup_vt = len(md5_val & md5_test)
        print(f"  {subj}: PASS | Group-disjoint: True | Both classes in all splits: True | Cross-split exact MD5 duplicates: T-V={dup_tv}, T-Te={dup_tt}, V-Te={dup_vt}")
        assert dup_tv == 0 and dup_tt == 0 and dup_vt == 0, f"{subj}: Exact duplicate clip waveforms across splits!"

    manifest_path = os.path.join(out_dir, "manifest.csv")
    table1a_path = os.path.join(out_dir, "tables", "table1a_splits.csv")
    excl_path = os.path.join(out_dir, "tables", "table1a_exclusions.csv")
    manifest_df.to_csv(manifest_path, index=False)
    summary_df.to_csv(table1a_path, index=False)
    excl_df.to_csv(excl_path, index=False)

    print(f"\nSaved manifest to: {manifest_path} ({len(manifest_df)} total rows; {len(active_manifest)} active clips)")
    print("\n=== EXCLUSION SUMMARY ===")
    print(excl_df.to_string(index=False))
    print("\n=== TABLE 1A: DATASET SPLIT SUMMARY (ACTIVE CLIPS) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/content/drive/MyDrive/MSDS/EE8950/Data")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interictal_block_size", type=int, default=60)
    args = parser.parse_args()
    audit_and_split(args.data_dir, args.out_dir, args.seed, args.interictal_block_size)