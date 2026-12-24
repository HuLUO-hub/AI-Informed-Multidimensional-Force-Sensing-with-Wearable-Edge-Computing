# Data and code availability

The [supplementary material](supplementary/JBHI_3767094_Supplementary_Material.pdf) describes the study design (S1–S4), experiments (S5–S7) and data availability (S8).

| Resource | Public files | Scope |
| --- | --- | --- |
| Tactile images | [Image manifest](examples/image_pairs.csv) and two [archives](examples/) | 48 index-matched left/right pairs from two tasks. Camera timestamps are unavailable. |
| Estimated forces | [S1 sequences](examples/S1_force_sequences.csv) | 120 saved samples per task, seven tasks. Excerpts may overlap training. |
| Gait inference | [S1 model and statistics](models/S1/) | One personalized ONNX classifier. Input is estimated force, not pixels. |
| Evaluation | [Predictions](results/), [partitions](splits/) and [provenance](provenance/) | Six analysis aliases. S1–S6 do not identify demographic rows by number. |
| Training | [Code](code/) and [configurations](configs/) | Full retraining requires the curated force files and compatible dependencies. |

Complete recordings, image-to-force weights and resumable training checkpoints are outside this release. Online deployment images were processed in rolling buffers and discarded after inference. The shared examples come from offline recordings.

In [frame_window_counts.csv](results/frame_window_counts.csv), `unknown` means the original acquisition count cannot be determined from the distributed records. Archived aligned frames and retained frames are separate measured counts. Saved indices do not identify trial boundaries, sampling intervals or independent sessions.
