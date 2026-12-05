# Reproduction guide

## Run the included S1 model

From the repository root:

```bash
python -m pip install numpy==1.26.4 onnxruntime==1.24.3
python scripts/run_example_classifier.py
```

The CPU demonstration reads 840 saved bilateral force samples (120 per class), constructs 140 windows of 24 samples with stride 5, applies the model-specific rich16 preprocessing, and compares the predicted labels with `examples/example_predictions.csv`. All 140 predictions matched in the 2026-12-05 check.

Required files are `examples/S1_force_sequences.csv`, `examples/example_predictions.csv`, `models/S1/c1_rich16.onnx` and `models/S1/feature_stats.json`. The image archives are optional for this command. The ONNX model performs force-to-class classification, not image-to-force estimation. The excerpts may overlap training data and are not an independent accuracy evaluation. See [README.md](README.md) and [examples/README.md](examples/README.md).

## Verification from included records

Run `python scripts/verify_evidence.py` using Python 3.10 or later. The verifier uses the standard library. It checks prediction accuracies, window counts and raw-frame disjointness of the included chronological and temporal-block window indices. Generated verification is saved under `provenance/verification.json`.

## Training from original offline data

Training requires original four-channel force files, suitable Python/PyTorch dependencies and user-adjusted paths. Complete training data and resumable training checkpoints are not bundled; one exported S1 ONNX inference model is included.

`code/tcnn_forces/model.py` defines the C1 four-branch architecture, `dataset.py` implements force loading, feature extraction and partition construction, and `train_personalized.py` provides personalized training. The locked-refit and evaluation scripts are included in the same directory. `configs/c1.yaml` supplies the C1 architecture and portable data-path placeholders. Preserve channel ordering, feature extraction, exclusions and split protocols. Review script CLI arguments before execution; historical orchestration scripts may reference external experiment locations and have not been end-to-end retrained in this package.

Do not present lightweight verification as full training reproduction. Split indices are expressed in curated class-sequence coordinates and cannot recover lost bout boundaries. Raw-frame disjointness does not establish session independence or remove all temporal dependence.

## Provenance

`provenance/source_inventory.csv` records source hashes from the local project. Its paths use anonymized participant aliases and are logical archive references, not necessarily literal local filesystem paths. Exported files may be sanitized and need not have the source hash. `provenance/PACKAGE_SHA256.csv` records hashes of distributed files. Dates in protocol filenames describe analysis records, not participant acquisition dates.

The public `author_input/` forms retain historical placeholders and are not verified metadata. Complete participant identity mappings and private local records are not required to run the S1 example.
