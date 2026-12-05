import os
import argparse
import pandas as pd

SUBJECTS = ["Dog_1", "Patient_3", "Patient_4", "Patient_6"]


def build_step1a3_tables(manifest_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(manifest_path)
    active = df[~df["excluded"]].copy()

    all_tables = []
    for subj in SUBJECTS:
        sdf = active[active["subject"] == subj]
        total_active = len(sdf)
        rows = []

        for split_key, part_label in [("train", "Train"), ("val", "Validation"), ("test", "Test")]:
            pdf = sdf[sdf["split"] == split_key]
            n_ictal = int((pdf["label"] == 1).sum())
            n_inter = int((pdf["label"] == 0).sum())
            n_tot = len(pdf)
            split_pct = 100.0 * n_tot / total_active

            if split_key == "test":
                seizures = "N/A"
                inter_groups = "N/A"
            else:
                seizures = int(pdf[pdf["label"] == 1]["source_group"].nunique())
                inter_groups = int(pdf[pdf["label"] == 0]["source_group"].nunique())

            rows.append({
                "Subject": subj,
                "Partition": part_label,
                "Ictal clips": n_ictal,
                "Interictal clips": n_inter,
                "Actual split proportion": f"{split_pct:.2f}% ({n_tot}/{total_active})",
                "Seizures": seizures,
                "Interictal groups": inter_groups,
            })

        subj_table = pd.DataFrame(rows)
        all_tables.append(subj_table)

        out_csv = os.path.join(out_dir, f"table1a3_{subj}.csv")
        subj_table.drop(columns=["Subject"]).to_csv(out_csv, index=False)

        print(f"\n=== Table 1A.3 — {subj} ===")
        print(subj_table.drop(columns=["Subject"]).to_string(index=False))

    combined = pd.concat(all_tables, ignore_index=True)
    combined_path = os.path.join(out_dir, "table1a3_all_subjects.csv")
    combined.to_csv(combined_path, index=False)
    print(f"\nSaved combined Section 3.1.A.3 table to: {combined_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="results/manifest.csv")
    parser.add_argument("--out_dir", type=str, default="results/tables")
    args = parser.parse_args()
    build_step1a3_tables(args.manifest, args.out_dir)