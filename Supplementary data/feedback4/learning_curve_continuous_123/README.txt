Continuous-target learning-curve rerun (123 outputs x 9 sizes)
===============================================================

This package contains the complete 1,107-fit rerun, per-target metrics and training times, size-level means, figure, original run manifest, fixed target roster, raw fit log and 30-second system-load samples. No ESOM simulations were run. All 1,107 NMAE and NRMSE values exactly match the stored accuracy reference; no previous timing rows were used.

Figure S33 in the Supplementary materials is a montage of the current CV-parallel training-time curve (Figure S4) and the NRMSE and NMAE curves (Figures S34 and S35). The original single-plot output from the earlier target-parallel run remains in this package's `figures\learning_curve_continuous_123.png`.

Reproduction
------------
From a clean checkout/copy of this repository, with the recorded Python environment installed, run:

  "C:\Users\fattahia\AppData\Local\miniconda3\envs\p311\python.exe" "C:\Users\fattahia\Documents\GitHub\surrogate_test_sabine\paper revision 1\analysis\fb4_lc_continuous_R1.py" --workers-total 96

The driver uses the seed-7 split of 9,331 retained scenarios (7,931 development, 1,400 fixed test), nested default_rng(707) subsets (seed 7 + 700, matching the original curve driver), the original ten-draw/six-fold search and one compute thread per fit. It is resumable and writes to analysis\reviewer_runs_R1\feedback4\learning_curve_continuous_123; use a clean checkout/copy for an independent rerun so these completed rows are not resumed. Numeric features are standardised using the complete development split only; missing outputs are zero-filled after pivoting. Metrics use the same 1,400 test scenarios at every size: per-target NMAE is MAE divided by the population SD of that target over all 7,931 development scenarios, and NRMSE is RMSE divided by the same SD. Reported metric and timing means are unweighted arithmetic means over the same 123 targets. The run used seed 707 (split seed 7 + 700), matching the original curve driver; the manifest records a post-run correction of a descriptive seed string, with both executed and current source hashes.

Timing definition and caveats
------------------------------
The elapsed per-target timer includes category preparation and classifier and regressor RandomizedSearchCV fit/refit. For a continuous target whose curve model omits a classifier, it adds the main pipeline's one-class classifier search/refit. It excludes feature/data preparation and test prediction or metric calculation. The timer boundary aligns with the main-results training timer, but parallelism is scheduled across targets here and across CV fits in the main results; wall-clock times are not directly speed-comparable. Two-class cases retain the curve's existing RobustXGBC classifier implementation.

Run record
----------
Start/end (UTC): 2026-11-15T19:31:26.976+00:00 / 2026-11-15T22:38:04.304+00:00
Wall time: 3.110 h
Completed/failed fits: 1107 / 0; resume used: False
Peak overlapping fits / distinct worker PIDs: 96 / 96
System-load samples: 360; median/p90 system CPU: 100.0% / 100.0%
Worker CPU logical-equivalent median/p90: 94.22 / 95.16
Other workload logical-equivalent median/p90: 1.71 / 3.20
Minimum available RAM: 330.1 GB
Hardware: AMD EPYC 9475F, 48 physical cores / 96 logical processors, CPU-only; Windows processor groups contain 64 and 32 logical processors. Three isolated worker pools (48 + 16 in group 0, 32 in group 1) kept each fit single-threaded and respected Windows group limits. The main-results logs do not identify the exact CPU model, so full hardware equivalence is not claimed.
Software: Python 3.11.14, XGBoost 3.1.3, scikit-learn 1.5.2, NumPy 2.4.1, pandas 2.3.3, PyArrow 22.0.0, psutil 7.2.1.
CV emitted warnings when a rare class had five examples for six folds; there were no failed fits or retries.

Mean results by size
--------------------
size,targets,mean_nmae,mean_nrmse,mean_training_seconds_per_target
500,123,0.332525,0.465840,309.812
1000,123,0.289082,0.400613,436.155
2000,123,0.256370,0.358352,711.634
3000,123,0.241097,0.339578,879.446
4000,123,0.231429,0.327078,1047.595
5000,123,0.224175,0.317399,1176.462
6000,123,0.221100,0.313761,1279.342
7000,123,0.217239,0.308474,1367.766
7931,123,0.214512,0.305267,1226.186

The run_manifest.json records source/data hashes, the fixed test-ID hash, roster and nested-permutation hashes, all software versions, the processor-group allocation, and the complete protocol. The new 7,931 mean time is lower than the 7,000 mean; both are reported as observed under this shared workload and no monotonic timing trend is assumed.
