# Reproduction guide

Run commands from the repository root. The first two checks work with the public files alone. Training and deployment have separate data requirements.

## 1. Verify the archived results

With Python 3.10 or later, run `python scripts/verify_evidence.py`. This check uses the standard library and leaves the archived files unchanged. It checks the model checksum, 96 JPEG checksums, 48 bilateral image pairs, 840 force rows, split overlap, window counts, and accuracy summaries for all nine ablation conditions.

The printed values should match [verification.json](provenance/verification.json). The script exits with an error on a mismatch. Accuracies in that report are percentages. The [nine-condition table](results/nine_condition_summary.csv) stores fractions.

| Analysis | What to compare |
| --- | --- |
| Chronological holdout | [Frame and window counts](results/frame_window_counts.csv) yield 6,060 training, 962 validation and 964 test windows. [Predictions](results/subject_specific_predictions.csv) give 93.28% mean subject accuracy. |
| Repeated blocks | [Assignments](splits/temporal_blocks.csv) define 144-frame blocks with 120 usable frames and a 24-frame gap. [Predictions](results/ablation_predictions.csv) cover 9 conditions × 6 participants × 3 repeats × 140 test windows. The full model averages 86.35%. |
| Leave-one-subject-out | [Predictions](results/loso_predictions.csv) cover 7,986 windows across six held-out participants. Mean subject accuracy is 41.93%. |

Participant means give each participant equal weight. Pooling all correct predictions weights participants by window count and can yield a different value. Split indices use zero-based starts and exclusive ends within each curated participant and task sequence. Disjoint frame indices do not establish independent recording sessions.

## 2. Run inference on S1

Use a clean Python 3.11 or 3.12 environment.

```bash
python -m pip install -r requirements-example.txt
python scripts/run_example_classifier.py
```

Expected result: 140 matching predicted labels. The script takes 24 samples at a time, stepping by five within each task. It uses the [S1 statistics](models/S1/feature_stats.json) and the [exported classifier](models/S1/c1_rich16.onnx) on CPU. The [example guide](examples/README.md) explains image correspondence. The images are optional. These examples can overlap the training data and cannot measure held-out accuracy.

## 3. Rebuild the split indices from counts

In a separate training environment with the packages listed in [requirements-training.txt](requirements-training.txt), run:

```bash
python scripts/check_splits.py
```

This runs the training code's split functions with sequence lengths from the published frame counts. File discovery and force loading are replaced in memory. Each generated window is compared with the published indices, including its task, participant, split, repeat and block where applicable. The check needs no private recordings and never trains the model.

## 4. Train on compatible recordings

Use a separate Python 3.11 environment for the historical NumPy and scikit-learn pins. Install the appropriate PyTorch 2.6.0 build for the hardware and the remaining training requirements. The historical environment used CUDA 12.4. SciPy and Matplotlib versions were not recorded.

[configs/c1.yaml](configs/c1.yaml) defines the model, seed, data root, tail exclusions and output directory. The loader expects one naturally sorted NumPy file per frame for each participant and class. For example, the four directories for S1 slow walking are:

- `data/private/S1/L_Forces/pressure/1/`
- `data/private/S1/L_Forces/shear_stress/1/`
- `data/private/S1/R_Forces/pressure/1/`
- `data/private/S1/R_Forces/shear_stress/1/`

Use the same file order in all four directories. The loader truncates to the shortest channel and takes the mean of each nonempty array. Use a fresh cache directory when switching datasets. Adapt subjects and exclusions for new data. The archived CSV excerpts are too short to replace the curated files.

With compatible data, these commands start personalized validation, a LOSO plan and the original four-condition block plan, respectively:

```bash
python code/tcnn_forces/train_personalized.py --config configs/c1.yaml --validation-only
python code/tcnn_forces/run_loso_v2.py --config configs/c1.yaml --output runs/loso_plan --plan-only
python code/strict_repeated_block_ablation.py --phase plan --config configs/c1.yaml --protocol configs/blocks_original_four.json --output runs/blocks
```

The block script uses separate plan, train, audit, test and summarize phases. Its paired contrasts require the original four conditions. The [shear](configs/blocks_shear_extension.json) and [unilateral](configs/blocks_unilateral_extension.json) extensions share the split design. For joint comparisons use the [paired contrasts](results/paired_accuracy_contrasts.csv). Locked refit scripts require the original validation plan and artifacts. The [epoch record](provenance/chronological_refit_epochs.json) alone cannot replace them.

## File provenance

[Source inventory](provenance/source_inventory.csv) lists logical archive paths and original hashes. [Package checksums](provenance/PACKAGE_SHA256.csv) cover the distributed files except the checksum list itself. Use the Git commit ID to identify a particular version. See [data availability](DATA_AVAILABILITY.md) for the limits of the public records.
