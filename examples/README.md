# Anonymous tactile and force examples

Two ZIP archives contain 24 consecutive archived file indices each, from slow walking (class 1) and stair ascent (class 5): 48 bilateral frame pairs / 96 JPEG images. JPEG pixels and bytes are unchanged from the local replay archive; paths use analysis alias S1 and ZIP timestamps are neutralized. EXIF and JPEG comment metadata were absent in all selected images. Images show internal sensor texture, at the archived resolution of 400 × 400, not necessarily the original camera resolution.

`image_pairs.csv` explicitly supplies class labels, left/right paths, original archive indices and SHA-256 checksums. The class label is inherited from the source class directory and filename, not independently adjudicated from the image. The image pixels do not contain a written label.

`S1_force_sequences.csv` supplies 120 consecutive indices per class for seven classes, 840 rows total. Columns L_normal_N, L_shear_N, R_normal_N and R_shear_N are saved scalar estimates in newtons, exported losslessly to CSV precision from NPY scalars. Rows with archive indices 21–44 in classes 1 and 5 correspond by filename/index to the image pairs. This correspondence is not validation of the image-to-force mapping.

Continuity means consecutive saved indices. Missing timestamps and original bout boundaries prevent verification of uniform sampling, physical continuity or absence of concatenation seams. Sequence indices start at zero within the sample; archived file indices are not the zero-based partition coordinates in `splits/`. No duration in seconds is assigned.

These early-recording examples may have contributed to training. They demonstrate format and model execution, not independent held-out accuracy, and must not be used to replace the reported evaluation. S1 is an analysis alias, not a verified demographic P1 mapping. Original participant folder names are not distributed.

## Run the example classifier

Install `numpy` and `onnxruntime`, then run `python scripts/run_example_classifier.py` from the repository root. The script loads `models/S1/c1_rich16.onnx`, computes rich16 using the accompanying feature statistics, and verifies predicted labels against `example_predictions.csv`. It does not require PyTorch or execute a pickle checkpoint.

`sample_audit.json` describes checks performed during preparation. `class_labels.csv` supplies all class IDs. Complete raw recordings, image-to-force model validation, deployment timing measurements and original acquisition logs are not provided by these samples.
