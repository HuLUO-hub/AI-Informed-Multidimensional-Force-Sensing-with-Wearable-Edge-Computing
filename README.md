# AI-Informed Multidimensional Force Sensing with Wearable Edge Computing

Revision evidence for personalized gait recognition and regional load monitoring.

This repository contains supplementary analysis records for the minor revision: data accounting, reconstructed partition indices, archived prediction results, training code, and author completion forms. This is a revision preparation package, not a completed public release.

## Start here

- [Word supplementary material](supplement/JBHI_Supplementary_Material.docx)
- [Supplementary methods and evidence](supplement/SUPPLEMENTARY_MATERIAL.md)
- [Author completion guide](author_input/填写说明.md)
- [Data and code availability](DATA_AVAILABILITY.md)
- [Reproduction guide](REPRODUCIBILITY.md)

- [Anonymous tactile and force examples](examples/README.md)
- [Repository content review](REPOSITORY_CONTENT_REVIEW.md)

## Structure

`supplement/`: narrative supplement and frame/window tables.
`splits/`: chronological boundaries/windows and temporal block assignments/windows.
`results/`: archived predictions and participant-level results.
`configs/`: portable C1 and block protocol configurations.
`code/`: archived training implementation; `scripts/`: lightweight verification.
`provenance/`: source inventory, archived block manifests, refit epochs and package checksums.
`author_input/`: acquisition, ethics, participant mapping, task measurements and online experiment forms.

## Verify without raw data

Run `python scripts/verify_evidence.py` from the repository root. This recomputes accuracy summaries and verifies the partition accounting and frame disjointness. It does not retrain models or authenticate acquisition records.

A bounded anonymous image/force sample and one ONNX classifier are included under `examples/` and `models/S1/`; complete recordings and training checkpoints are not included. Online raw streams were not saved according to the author. Missing online details are visibly marked; no synthetic measurements have been substituted. S1–S6 are analysis aliases and must not be assumed to equal manuscript demographic P1–P6.

## Release status

AUTHOR_INPUT_NEEDED. Complete the forms and confirm data access and licensing before designating this package submission-ready. This repository is maintained as a private working version until missing author information is completed.
