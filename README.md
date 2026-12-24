![Graphical abstract](assets/graphical-abstract.jpg)

# AI-Informed Multidimensional Force Sensing with Wearable Edge Computing

Public research materials for personalized gait recognition and regional load monitoring: an anonymized single-participant demonstration, classifier code and an exported model, together with archived evaluation and data-partition records.

## Single-participant example (S1)

S1 is an anonymized analysis alias. The following data, feature statistics and classifier belong to the same archived participant example.

| Component | File | Contents |
| --- | --- | --- |
| Bilateral tactile images: slow walking | [S1_class01_tactile_sequence.zip](examples/S1_class01_tactile_sequence.zip) | 24 saved left/right frame pairs |
| Bilateral tactile images: stair ascent | [S1_class05_tactile_sequence.zip](examples/S1_class05_tactile_sequence.zip) | 24 saved left/right frame pairs |
| Image labels and correspondence | [image_pairs.csv](examples/image_pairs.csv) | Class labels, left/right paths, archive indices and image SHA-256 hashes |
| Bilateral force sequences | [S1_force_sequences.csv](examples/S1_force_sequences.csv) | 120 samples per class across seven classes; 840 rows |
| Class definitions | [class_labels.csv](examples/class_labels.csv) | Seven class IDs and task names |
| Personalized classifier | [c1_rich16.onnx](models/S1/c1_rich16.onnx) | C1 four-branch temporal convolutional network |
| Preprocessing statistics | [feature_stats.json](models/S1/feature_stats.json) | Statistics required by this model |
| Model metadata | [model_card.json](models/S1/model_card.json) | Architecture, channel order, model hash and scope |
| Runnable inference | [run_example_classifier.py](scripts/run_example_classifier.py) | Force-window preprocessing, ONNX inference and prediction comparison |
| Reference predictions | [example_predictions.csv](examples/example_predictions.csv) | 140 archived demonstration predictions |

The 96 JPEG images contain internal tactile sensor texture at 400 x 400 pixels. Labels are provided by the class-specific paths and CSV manifest; they are not text embedded in the image pixels. Image archive indices 21–44 in classes 1 and 5 correspond to entries in the force CSV by class and saved-file index.

**Executable scope:** the included demonstration runs **saved force estimates -> rich16 features -> gait-class logits**. The tactile images are supplied for inspecting data format and correspondence. An executable image-to-force estimator and its calibration weights are not included; the ONNX classifier does not accept images.

## Run the S1 classifier

Use Python 3.10 or later. Clone this repository (or download and extract its ZIP), then run from the repository root:

```bash
git clone https://github.com/HuLUO-hub/AI-Informed-Multidimensional-Force-Sensing-with-Wearable-Edge-Computing.git
cd AI-Informed-Multidimensional-Force-Sensing-with-Wearable-Edge-Computing
python -m pip install numpy==1.26.4 onnxruntime==1.24.3
python scripts/run_example_classifier.py
```

Expected output:

```text
PASS: 140 demonstration predictions match. Not a held-out accuracy evaluation.
```

The CPU example requires neither PyTorch nor a GPU. It reads the force CSV directly; extracting the image ZIP files is optional and is not required for classification. The script checks predictions against the included reference CSV and prints the comparison result.

### Input and preprocessing

- Physical channels, in this order: `L_normal_N, L_shear_N, R_normal_N, R_shear_N` (newtons).
- Each input window contains 24 samples, with a demonstration stride of 5 samples.
- Four feature families are concatenated: raw-force normalization using the supplied statistics, raw-force normalization within the window, signed first-difference normalization using the supplied statistics, and signed first-difference normalization within the window.
- Within each family the four physical channels retain the order above. First differences start with zero; normalization uses epsilon `1e-6`, and features are clipped to `[-8, 8]`.
- ONNX input: float32 `[batch, 16, 24]`; output: seven logits `[batch, 7]`. The script uses batch size 1 and maps `argmax + 1` to class IDs.

| ID | Task |
| --- | --- |
| 1 | Slow walking |
| 2 | Fast walking |
| 3 | Ramp ascent |
| 4 | Ramp descent |
| 5 | Stair ascent |
| 6 | Stair descent |
| 7 | Turning |

These short excerpts may have contributed to training. Running them verifies model execution and correspondence with stored predictions; it does **not** establish independent test accuracy. Consecutive saved indices do not establish uninterrupted physical walking, uniform sampling or absence of concatenation seams. See [sample details](examples/README.md).

## Corresponding training code

| Purpose | Location |
| --- | --- |
| C1 four-branch TCN architecture | [code/tcnn_forces/model.py](code/tcnn_forces/model.py), class `MultiBranchTCNForces` |
| Force loading, rich16 features and split construction | [code/tcnn_forces/dataset.py](code/tcnn_forces/dataset.py) |
| Personalized training | [code/tcnn_forces/train_personalized.py](code/tcnn_forces/train_personalized.py) |
| Locked refitting and evaluation | [refit_locked_modality.py](code/tcnn_forces/refit_locked_modality.py), [evaluate_locked_modality_test.py](code/tcnn_forces/evaluate_locked_modality_test.py) |
| C1 configuration | [configs/c1.yaml](configs/c1.yaml) |
| Historical training dependencies | [requirements-training.txt](requirements-training.txt) |

The C1 configuration specifies branch widths 16 and 32, kernel size 3 and mean pooling. The corresponding PyTorch architecture has 34,631 trainable parameters. The supplied S1 ONNX file is an archived personalized chronological-refit deployment export; it must be used with its accompanying feature statistics.

Full retraining requires the original curated participant data and adapted filesystem paths. The demonstration CSV is not a replacement for the complete training/validation/test data, and no resumable PyTorch checkpoint is included. The archived training workflows have not been rerun end to end as part of this repository check. See the [reproduction guide](REPRODUCIBILITY.md).

## Verify archived evaluation records

```bash
python scripts/verify_evidence.py
```

This standard-library-only script recomputes archived prediction summaries, checks window counts and checks raw-frame disjointness of the stored partition indices. It writes `provenance/verification.json`. It does not measure temporal autocorrelation, recover lost bout boundaries or independently validate acquisition records.

| Folder | Purpose |
| --- | --- |
| `examples/`, `models/S1/` | Single-participant demonstration described above |
| `code/`, `configs/`, `scripts/` | Archived training code, configurations and executable checks |
| `splits/` | Curated-sequence partition boundaries and window indices |
| `results/` | Archived predictions and participant-level summaries |
| `provenance/` | Source inventories, refit records and file checksums |
| `author_input/` | Historical author-completion forms; placeholders are not confirmed experimental metadata |

## Verification and availability

Checked on 2026-12-05 using local files whose Git blob hashes matched the corresponding GitHub files:

- All 140 S1 demonstration predictions matched the reference predictions.
- All 96 image byte hashes matched the manifest, and all 48 image-pair records matched force entries by participant, class and archive index.
- The ONNX SHA-256 matched the model card, and its input/output shapes matched the preprocessing and class definitions.
- The archived evidence verification script passed. Training-source syntax was checked; full retraining and image-to-force validation were not performed.

This is a **public example and archived-evidence repository**, not a release of all participant recordings or all experiments from subsequent manuscript revisions. S1–S6 are analysis aliases; do not infer demographic participant identities from their numbering. Original participant folder names are not part of the example.

Complete raw recordings, full training checkpoints and raw streams from supplemental online tests are not included. See the [supplementary material](#supplementary-material) for additional methods and results. See [data availability](DATA_AVAILABILITY.md) and [license status](LICENSE_NOTICE.md). Public visibility does not itself grant an open-source or data-reuse license; no license has yet been selected.

## Publication and citation

Accepted for publication in the *IEEE Journal of Biomedical and Health Informatics* (JBHI).

H. Luo, Z. Wang, Y. Ma, F. Wang, Q. Huang, J. Li, X. Ma, and W.-M. Chen, “AI-Informed Multidimensional Force Sensing with Wearable Edge Computing for Personalized Gait Recognition and Regional Load Monitoring,” *IEEE Journal of Biomedical and Health Informatics*, accepted for publication, doi: [10.1109/JBHI.2026.3767094](https://doi.org/10.1109/JBHI.2026.3767094).

<details>
<summary>BibTeX</summary>

```bibtex
@article{Luo2026Gait,
  author  = {Luo, Hu and Wang, Zesheng and Ma, Yuxin and Wang, Fanjie and Huang, Qiuhui and Li, Jiewen and Ma, Xin and Chen, Wen-Ming},
  title   = {{AI}-Informed Multidimensional Force Sensing with Wearable Edge Computing for Personalized Gait Recognition and Regional Load Monitoring},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  note    = {Accepted for publication},
  doi     = {10.1109/JBHI.2026.3767094}
}
```

</details>

## Supplementary material

[View the supplementary material (PDF, 10 pages)](supplementary/JBHI_3767094_Supplementary_Material.pdf)

Sections S1–S8 describe the participants, task annotations, data provenance and evaluation protocols. They also report personalization and ablation results, online timing, sustained operation and calibration-range checks, and explain how to access the data and code.
