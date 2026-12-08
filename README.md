# End-to-End Reproduction Commands (`Seed = 42`, `30 Epochs`)

You can reproduce the entire pipeline either by running **`EE8950ClassProject_Final.ipynb`** top-to-bottom in Google Colab or by executing the following sequential CLI commands from the repository root:

```bash
# 0. Download 4 subject from huggingface into /content/local_data repo_id = "eliethio/iEEG_4subject_raw" filename = "eeg_4subjects_full_raw.zip"
# 1. Inspect raw files, deduplicate via MD5, generate group-disjoint splits, and export Step 1 tables
python src/audit_inspect.py --data_dir /content/local_data
python src/data_audit.py --data_dir /content/local_data --out_dir results --seed 42
python src/generate_step1_tables.py --manifest results/manifest.csv --out_dir results

# 2. Compute training-only EDA and freeze channel-wise z-score statistics
python src/eda_preprocess.py --manifest results/manifest.csv --out_dir results

# 3. Run pre-training forward-shape, component gradient, and 8-clip overfit diagnostics
python src/diagnostics.py

# 4. Train all 12 subject-model combinations (30 epochs, B=32, AdamW) and evaluate frozen checkpoints
python src/run_experiment.py \
    --models cnn transformer_main transformer_ablation_nopos \
    --epochs 30 \
    --seed 42

# 5. Regenerate all diagnostic tables and figures across Steps 2–5
python src/plot_step2_cnn.py
python src/plot_step3_transformer.py
python src/plot_step4_ablation.py
python src/plot_step5_errors.py
```
