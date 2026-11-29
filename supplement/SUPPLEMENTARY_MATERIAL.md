# Supplementary methods and evidence

## S1 Experimental provenance

According to the authors, the revised offline evaluation reanalyses existing participant recordings following identification of leakage in the historical overlapping-window random split. Additional sustained edge inference and challenging-environment evaluations were conducted during revision. Task geometry was assessed after the previous review. Acquisition dates, dates of retrospective route measurement and the scope of approval FE23164I must be completed in the author forms. File modification and training dates are not acquisition dates.

This package is a retrospective compilation of preserved analysis records, not a contemporaneous acquisition log. Original bout boundaries are not preserved in the available analysis manifests. Independent trial/session totals and the number of windows crossing concatenation seams remain unresolved.

## S2 Data organization and accounting

Recordings were organized by participant and class. Four aligned scalar channels represent left normal, left shear, right normal and right shear forces. Same-class segments were assembled into class-indexed sequences. Each sequence was capped at 1,200 frames. Stair-ascent sequences S2 and S4 used exclusive cutoffs of 1,000 and 1,100 frames. These retrospective exclusions were based on distribution changes and model-error inspection; independent source confirmation remains unresolved.

Table S1 (`tables/S1_frame_window_counts.csv`) contains 42 participant–class rows. Archived aligned lengths are not necessarily complete acquisition counts. With window length 24 and stride 5, archived lengths reproduce 8,782 unsplit windows. Applying retained-length rules gives 8,731 windows (51 fewer). Partitioning, purging and generating windows separately gives 7,986 windows (745 fewer): 6,060 training, 962 validation and 964 test. Counts describe windows, not independent trials or gait cycles.

## S3 Chronological protocol

For retained length L, boundaries are a=int(0.70L) and b=int((0.70+0.15)L), using the implementation's floating-point arithmetic. Intervals are [0,a), [a+23,b), [b+23,L). Windows have 24 frames and stride 5, and must fit wholly within their partition. CSV frame indices are zero-based and end-exclusive in the assembled class sequence, not original camera frame numbers. Final C1 fitting uses the original train/validation window union, with the validation-selected epoch count recorded in `provenance/chronological_refit_epochs.json`.

No shared raw frames across these intervals does not establish independent sessions, intact unseen trajectories, or absence of temporal autocorrelation. Performance is a within-session estimate conditional on curation. The historical data had been used during prior development.

## S4 Repeated temporal blocks

Each retained sequence is divided into complete 144-frame blocks. Only the first 120 frames form windows; the final 24 form a gap. Incomplete tails are unused. Three repeats select validation and test blocks using preserved permutations. The seed is 20260806 + participant_index × 10007 + class_id × 1009, with zero-based participant index. Actual permutations and assignments are provided in `splits/temporal_blocks.csv` and archived manifests. Each participant has 140 test windows per repeat; each condition totals 2,520 predictions.

Training normalization uses training blocks only. Validation macro-F1 selects checkpoints; no train/validation refit is used for this block protocol. The chronological and block estimates differ in training amount, refitting and test location, so their difference is not a controlled single-factor effect.

## S5 Model and training

C1 is a four-branch TCN with rich16 features, channels [16,32], kernel size 3, dropout 0.1 and mean pooling. The archived block runs report 34,631 parameters. Configuration specifies batch size 64, learning rate 0.001, weight decay 0.0001, gradient clipping 1.0, label smoothing 0.05, sqrt-inverse class weighting, maximum 100 epochs and early-stopping patience 20. C1 augmentation is disabled. See configurations and implementation for exact feature definitions and seed handling. Later shear and unilateral extensions are separately documented; the original four-condition protocol does not describe all nine conditions.

## S6 Results and uncertainty

Archived predictions reproduce participant-mean chronological accuracy 93.28% ± 4.08% (899/964 pooled correct), and LOSO accuracy 41.93% ± 15.60% (7,986 predictions). Participant-mean accuracy and pooled accuracy are distinct summaries.

Three-repeat participant means give block full-input accuracy 86.35% ± 3.62%, bilateral normal-only 62.62% ± 11.48%, and bilateral shear-only 62.70% ± 6.98%. The full-minus-normal paired difference is 23.73 percentage points (descriptive 95% t interval 13.42–34.04); full-minus-shear is 23.65 (19.07–28.23). The independent unit is six participants. Intervals are unadjusted and descriptive; they do not establish multiplicity-corrected significance. The gain is compatible with complementary features but does not prove a physiological mechanism.

## S7 Supplemental online evaluations

AUTHOR_INPUT_NEEDED: complete `author_input/online_experiments.csv` for sustained inference and challenging-environment testing separately. Authors report that raw online data were not saved. Retained summaries, notes or timing logs, if any, must be distinguished from unavailable raw streams. Specify acquisition date, duration, participants, model versions, exposure/reference policy, timing boundary, hardware/backend, rates, power and assessment method.

Do not transfer the older 20-minute 124.7-ms archive into the later one-hour 174.4-ms report without establishing version correspondence. Input sampling jitter cannot be inferred from label interval variability, nor training acquisition rate from replay throughput. If timestamps are unavailable, mark jitter unavailable rather than supplying a reconstructed measurement. Observer-estimated recognition rates remain exploratory; no exact numerator or denominator should be invented.

## S8 Remaining limitations and completion requirements

Complete ethics coverage, acquisition dates, demographic mapping, route measurement provenance, transition treatment and reference-refresh details. Force out-of-calibration fractions require complete nonduplicated force samples and have not been computed here. Bench calibration does not establish in-vivo absolute-force accuracy. Repository availability, raw-data access and licensing remain author decisions. This supplement is not submission-ready until the author fields and evidence status are resolved.
