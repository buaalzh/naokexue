# Frozen native transfer to existing continuous inputs

Decision follows completed593381 PASS, not a rescue of an unsuccessful gate.
Use all20 final native checkpoints, seeds65301-65305, modes0/1/4/5, without
training, readout fitting, calibration, new strengths or checkpoint selection.
Evaluate the pre-existing1000 continuous XOR inputs from593369_r1, generator
seed72001,250 per quadrant, SHA256
b998e1b2c17b86de36207bcdfa6a7a6f9b8a6819982632629ff6cb8cb4a60203.
This set was already examined in earlier work. Call it reused-input transfer,
not untouched independent confirmation. Do not choose another draw if it fails.

## One endpoint

Native output probabilities on all1000inputs, fixed threshold0.5, cross-entropy
and accuracy; report quadrants, all individual seeds, mean/SD, paired t95%CI
and exact two-sided sign-flip. No hidden linear-probe fit in this study.
Keep seeds paired and separate from exploratory64101/64102.

Transfer gate repeats the completed study's practical thresholds: centered
mean accuracy>=65%; centered-reference and centered-reassigned mean accuracy
gains>=3pp and CE reductions>=.02, with at least4/5positive for each metric.
Report full-tonic separately; no automatic accuracy superiority claim over it.
n5exactminimum p=.0625. Failure does not erase the completed400grid result.
No additional seeds, training or input-set search follows a failed endpoint.

## Implementation

Reuse the verified593369_r1 frozen-inference binary, whose only change from
593368 is allowing arbitrary evaluation input ordering when restoring weights.
Do not modify either source tree. Restore six final arrays from593381/runs,
reset dynamics with the original burn-in, numex0, same500neurons/durex8/alpha2,
original tonic parameters. Record checkpoint/source/input hashes before running;
prove all six before/after arrays identical, empty trainingcost,1000finite
predictions and exact input/label order. Preflight compares both binaries on
the original balanced mini-grid using new checkpoints, four modes perhost.
Then check eight existing arbitrary-order inputs with the same frozen weights.
A12/N8 concurrent evaluations within current16CPU quotas. Freeze launch hashes
and never rerun completed models or hot-edit worker/source. Files stay in a new
native_input_transfer_593383 directory. No official event test or newdataset.
