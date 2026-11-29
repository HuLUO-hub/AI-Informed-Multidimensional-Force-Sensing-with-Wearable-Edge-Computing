# Repository content review

## Useful reviewer-facing materials

The per-participant/class counts, partition indices and seeds, original-versus-retained window accounting, participant-level predictions, paired effect summaries, model configurations and source hashes address the reviewer's requests for a documented analysis trail. The anonymous examples and one exported classifier additionally demonstrate data format and executable inference. They do not replace original acquisition logs or resolve missing bout boundaries.

## Internal working materials

`author_input/` is for author completion, not a final scientific attachment. The Word supplement is maintained separately outside this repository. Keep these in the private working repository; prepare a separate finalized release when the missing information is resolved. Journal Word and narrative supplementary attachments have been removed from the current branch; numerical evidence is retained.

## Optional or unnecessary for the present sample release

- Six personalized classifier checkpoints: one ONNX classifier with its normalization statistics is sufficient for a format/inference demonstration.
- Original PyTorch refit checkpoints: unnecessary here, may embed local paths and participant identifiers, and require pickle-based loading.
- TorchScript copies of the same classifier: duplicate the included ONNX demonstration.
- Image-to-force ONNX models: locally available at approximately 41 MB and 128 MB, but not included in this bounded sample release. Their calibration and correspondence to the archived scalar series require separate explanation.
- Optical-arrow images: derived processing intermediates, not necessary alongside the selected tactile image examples.
- Large complete recordings, temporary files, caches, failed experiments and obsolete C6/refit-ablation results: not necessary for this release.
- Machine-readable indices and prediction records overlap with narrative tables by design: retain them because they allow numerical checks.

## Unresolved evidence

Acquisition dates, ethics scope, demographic alias mapping, training acquisition rate, concatenation seams, complete in-vivo out-of-range force fractions and supplemental online details remain separately tracked. The added examples do not establish these facts. Repository visibility is unchanged.
