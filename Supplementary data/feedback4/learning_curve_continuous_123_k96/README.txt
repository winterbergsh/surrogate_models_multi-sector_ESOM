K=96 CV-parallel learning-curve timing run
===========================================

This is the separate sequential-target, CV-parallel run used for Figure S4. It contains 123 continuous targets x nine nested sizes (1,107 full-run rows). No ESOM simulations were run.
The four-target full-size gate is retained separately under gate_refresh and its timings are not used in the final 123-target means; those four target-size pairs were refit after the full run.

Mean results by training size
size,targets,mean_nmae,mean_nrmse,mean_seconds_per_target,median_seconds_per_target,q25_seconds,q75_seconds
500,123,0.332525,0.465840,15.865,15.329,13.690,18.631
1000,123,0.289082,0.400613,17.257,16.862,15.588,17.339
2000,123,0.256370,0.358352,21.630,20.016,19.237,21.205
3000,123,0.241097,0.339578,24.516,23.535,22.882,27.069
4000,123,0.231429,0.327078,28.206,27.525,26.741,30.535
5000,123,0.224175,0.317399,31.341,30.820,30.167,33.535
6000,123,0.221100,0.313761,34.040,34.032,32.866,35.731
7000,123,0.217239,0.308474,36.729,36.913,35.837,38.628
7931,123,0.214512,0.305267,39.052,39.514,38.166,40.761

The 7,931-scenario mean is 39.052 seconds per target, 7.8% from the Table S6 K=96 reference (within the 30% threshold).

Protocol and timer
Targets were run sequentially. Each classifier and regressor search used RandomizedSearchCV(n_jobs=96), ten draws, six-fold CV, random_state=7, and the existing main-pipeline distributions. XGBoost and BLAS were limited to one thread per fit. Timing starts immediately before category preparation and ends after the regressor search/refit; for continuous targets it includes the main pipeline's one-class classifier search/refit. Data loading, scaling, test prediction and metric calculation are excluded.
The Windows loky backend failed during its untimed warm-up at the OS wait-handle limit before any target fit. The successful run used one reusable joblib threading backend pool. The manifest records the failure, measured CV-fit overlap and per-fit/per-score durations. The old one-thread-per-fit, target-parallel timing rows were not used. Earlier target-parallel results remain in Table S69; this CV-parallel series is reported in Table S70 and Figure S4. Figure S33 in the supplement is a montage of Figures S4, S34 and S35.

Run environment and shared workload
Start UTC: 2026-11-18T16:08:12.903+00:00
Full-run completion UTC: 2026-11-19T00:36:55.310+00:00
Gate-refresh completion UTC: 2026-11-19T00:43:11.566+00:00
Elapsed full run: 30522.40771484375 seconds
Elapsed gate refresh: 146.57468032836914 seconds
CPU: AMD EPYC 9475F 48-Core Processor; 48 physical / 96 logical processors.
Software: Python 3.11.14, XGBoost 3.1.3, scikit-learn 1.5.2, NumPy 2.4.1, pandas 2.3.3, joblib 1.5.3.
Peak concurrent CV fits: 60.
Windows reported processor groups of group 0: 64 logical processors; group 1: 32 logical processors; at the recorded in-run snapshot, 101 analysis threads in group 0. The 10-draw x six-fold regressor search has 60 CV fit tasks per target-size pair, so n_jobs=96 does not imply 96 simultaneous fits; the maximum observed overlap was 60. This fit overlap was within the 64 logical processors available to the observed analysis threads.
Non-runner CPU logical-equivalent median/p90 (not user-attributed): 14.518 / 92.948; combined load samples: 10171, sampled every 3 seconds during the full run and gate refresh.
The main-results log does not identify its CPU model, so hardware equivalence is unverified. Times are not isolated speed benchmarks.
A copy of the reproducibility package is in R1/Supplementary data/feedback4/learning_curve_continuous_123_k96.
The repository package stores cv_fit_score_details.jsonl as cv_fit_score_details.jsonl.gz to reduce transfer size; the compressed file contains the complete per-fit/per-score timing records. Decompress it with Python gzip or another gzip utility before line-oriented analysis. The original uncompressed runner output is retained locally; the manifest records its SHA-256.
Example extraction: python -c "import gzip,shutil; s=gzip.open('cv_fit_score_details.jsonl.gz','rb'); d=open('cv_fit_score_details.jsonl','wb'); shutil.copyfileobj(s,d); s.close(); d.close()".
For two-class category/REST outcomes, the learning-curve classifier remains the existing RobustXGBC binary-logistic implementation; the main single-target script uses multiclass softprob. The one-class branch includes the main pipeline's classifier search/refit in the timer. Per-fold fit/score event logging occurs inside the measured RandomizedSearchCV wall time; its I/O overhead was not measured separately.

Reproduction
From the repository root, with Python 3.11.14 and the package versions above:
python "paper revision 1\analysis\fb4_lc_k96.py" --pilot
python "paper revision 1\analysis\fb4_lc_k96.py" --full
python "paper revision 1\analysis\fb4_lc_k96_refresh_gate.py"
The gate-refresh step replaces the four gate rows in the full per-target file with fresh fits and stores the original gate records separately. It requires the full run to complete successfully. The run is resumable from the per-target CSV.
Figure generation: python "paper revision 1\analysis\fb4_s4_timing_figure.py" --figure-only (Figures S4, S34 and S35). To rebuild documents and the package, run the same script with --docx-only in an environment with the required packages, including python-docx.

The repository data/SSEREP 10K inputs are required to rerun the analysis. Files: continuous-target roster, per-target CSV, summary CSV, compressed per-CV fit/score JSONL.gz archive, shared-system-load samples, processor-affinity observation, source/environment manifest, gate-refresh files and figures are stored in this folder or its gate_refresh subfolder.
