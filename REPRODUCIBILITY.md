# Reproduction guide

## Verification from included records

Run `python scripts/verify_evidence.py` using Python 3.10 or later. The verifier uses the standard library. It checks prediction accuracies, window counts, frame disjointness and archived block identities. Generated verification is saved under `provenance/verification.json`.

## Training from original offline data

Training requires original four-channel force files, suitable Python/PyTorch dependencies and user-adjusted paths. These inputs and weights are not bundled. `code/tcnn_forces/` contains the archived implementation, while `configs/c1.yaml` supplies portable paths and aliases. Preserve the documented channel ordering, feature extraction, exclusions and split protocols. Review script CLI arguments before execution; historical orchestration scripts may still reference external experiment locations and have not been end-to-end retrained in this package.

Do not present this lightweight verification as full training reproduction. Split indices are expressed in curated class-sequence coordinates. They cannot recover lost bout boundaries. The training code is an archived implementation with documented configuration, not a newly validated installation package.

## Provenance

`source_inventory.csv` records source hashes from the local project. Its paths use anonymized participant aliases and are logical archive references, not necessarily literal local filesystem paths. Exported files may be sanitized and need not have the source hash. `PACKAGE_SHA256.csv` records hashes of actual distributed files. Dates in protocol filenames describe analysis records, not participant acquisition dates.
