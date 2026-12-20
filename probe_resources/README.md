# Hidden-state linear probe reconstruction

The archive supplies the original H1/H2 population event-rate monitors for all
five circuit seeds and four original allocation conditions. Each gzip file is
a lossless copy of one monitor. `raw_manifest.json` records the SHA-256 of its
uncompressed original. No remote login or private directory is required.

From the root of Online Resource 3, run:

```bash
python code/reproduce_hidden_probe.py --output probe_check
```

Dependencies are NumPy, pandas, SciPy and scikit-learn. A verified reconstruction
used NumPy 1.26.3 and scikit-learn 1.6.1; these describe the reconstruction
environment, not a newly inferred historical installation.

For each population and input index j (zero-based), the feature is the mean of
column 3 (event rate) over monitor times strictly between `70+8*j+4.4` and
`70+8*(j+1)` seconds. Samples are recorded every 0.4 s. The original collector
used 1e-6 s endpoint guards; the reconstruction retains them. The 70-s offset
precedes the replayed input sequence. Features have two columns, H1 then H2.

The first 2,000 replay inputs fit StandardScaler and an L2 logistic regression:
`C=1`, `solver='lbfgs'`, `max_iter=2000`, `tol=1e-4`, an intercept and no class
weights. The remaining 400 grid inputs use that fitted transform and model.
Fits are separate for each circuit seed and condition. Neural weights are
frozen, classifier hyperparameters are fixed, and the probability threshold is
0.5. Grid labels are used for scoring, not fitting.

The script verifies all monitor hashes, extracts features, checks the original
feature table, reconstructs predictions using the original stored coefficients,
then refits and compares all 8,000 hidden-probe predictions. It writes a report
and 20 score rows. The archived feature table also retains input-population
features, and the original coefficient file retains other exploratory readouts;
this script reconstructs the hidden-state readout reported in the manuscript.

Expected mean accuracies (%): reference 87.05, full tonic 84.30, centered 85.10,
reassigned 85.55. Reconstruction does not add observations to the paper.
