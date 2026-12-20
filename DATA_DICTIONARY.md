# Online Resource 2: Data Dictionary

Bytes and row order are preserved. Empty CSV fields remain missing; no imputation.
Seeds 65301-65305 are the replication units. Inputs are reused, not new confirmations.
Mode 3 is the post-result missing-arm extension. Do not pool probe types.

## inputs/continuous_1000.txt

Rows: 1000; whitespace-separated, no header.
Columns: x and y in [0,1], then binary XOR target.
train: 2,000 ordered inputs; grid: 400 balanced midpoint inputs;
continuous_1000: archived reused 1,000-input transfer order.

## inputs/grid.txt

Rows: 400; whitespace-separated, no header.
Columns: x and y in [0,1], then binary XOR target.
train: 2,000 ordered inputs; grid: 400 balanced midpoint inputs;
continuous_1000: archived reused 1,000-input transfer order.

## inputs/train.txt

Rows: 2000; whitespace-separated, no header.
Columns: x and y in [0,1], then binary XOR target.
train: 2,000 ordered inputs; grid: 400 balanced midpoint inputs;
continuous_1000: archived reused 1,000-input transfer order.

## source_data/aggregate_results.csv

Derived across-seed summaries from current plotting workflow.
Rows: 33. Columns:

- `task`: grid, continuous, or feedback analysis.
- `condition`: Human-readable mode label.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `metric`: Metric name; accuracy_gain_pp is percentage points; ce_reduction is positive benefit.
- `n`: Number of paired seeds contributing to the statistic.
- `mean`: Across-seed mean; aggregate accuracy/recall values are percentages.
- `sd`: Across-seed sample SD (ddof=1).
- `low`: Lower 95% Student-t interval endpoint.
- `high`: Upper 95% Student-t interval endpoint.
Observed `metric` values: accuracy, auc, ce, recall0, recall1.

## source_data/component_predictions.csv

593387 mean-only missing-arm predictions (mode 3).
Rows: 2000. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `index`: Archived zero-based row within the named evaluation/probe stream.
- `target`: Binary XOR target (0 or 1).
- `probability`: Archived decoded probability for target 1.

## source_data/continuous_predictions.csv

593383 reused 1,000-input transfer predictions.
Rows: 20000. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `index`: Archived zero-based row within the named evaluation/probe stream.
- `target`: Binary XOR target (0 or 1).
- `probability`: Archived decoded probability for target 1.

## source_data/continuous_scores.csv

593383 continuous-input seed summaries.
Rows: 20. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `accuracy`: Correct classification fraction [0,1] in seed score tables.
- `ce`: Mean binary cross-entropy, natural logarithms.
- `quadrant0`: Accuracy fraction in quadrant q=x_bit+2*y_bit.
- `quadrant1`: Accuracy fraction in quadrant q=x_bit+2*y_bit.
- `quadrant2`: Accuracy fraction in quadrant q=x_bit+2*y_bit.
- `quadrant3`: Accuracy fraction in quadrant q=x_bit+2*y_bit.

## source_data/counter_per_seed.csv

593385 archived update/clipping counters.
Rows: 40. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `stage`: Training stage; fresh-process restart restores weights, not all state.
- `count`: Archived tonic-update counter.
- `added_mass`: Archived summed tonic additions.
- `clips`: Archived clipping counter.
- `clip_fraction`: Archived clips/count; empty when count is zero (not zero-imputed).

## source_data/feedback_interaction_per_seed.csv

Derived paired feedback interaction.
Rows: 5. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `live_ce_benefit`: Reference CE minus centered CE under live feedback.
- `free_ce_benefit`: Reference CE minus centered CE under preceding-free feedback.
- `interaction`: live_ce_benefit minus free_ce_benefit.

## source_data/feedback_predictions.csv

593384 preceding-free feedback predictions.
Rows: 8000. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `feedback`: live or free (preceding-window replay); not a rate-matched control.
- `index`: Archived zero-based row within the named evaluation/probe stream.
- `target`: Binary XOR target (0 or 1).
- `probability`: Archived decoded probability for target 1.
Observed `feedback` values: free, live.

## source_data/feedback_scores.csv

593384 live/free reference/centered seed summaries.
Rows: 20. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `feedback`: live or free (preceding-window replay); not a rate-matched control.
- `accuracy`: Correct classification fraction [0,1] in seed score tables.
- `ce`: Mean binary cross-entropy, natural logarithms.
Observed `feedback` values: free, live.

## source_data/geometry_per_seed.csv

593386 archived output-geometry summaries; not recomputed here.
Rows: 50. Columns:

- `setting`: Archived evaluation setting.
- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `accuracy`: Correct classification fraction [0,1] in seed score tables.
- `ce`: Mean binary cross-entropy, natural logarithms.
- `recall0`: Class-0 recall fraction.
- `recall1`: Class-1 recall fraction.
- `positive_fraction`: Fraction of positive predictions.
- `auc`: Area under the ROC curve.
- `signed_margin`: Mean (2*target-1)*(probability-0.5).
- `b0`: Mean of the four quadrant-mean logits L00,L10,L01,L11.
- `bx`: (-L00+L10-L01+L11)/4 for quadrant-mean logits.
- `by`: (-L00-L10+L01+L11)/4 for quadrant-mean logits.
- `xor_component`: (-L00+L10+L01-L11)/4 for quadrant-mean logits.
Observed `setting` values: continuous_live, grid_free, grid_live.

## source_data/grid_inputs.txt

Rows: 400; whitespace-separated, no header.
Columns: x and y in [0,1], then binary XOR target.
train: 2,000 ordered inputs; grid: 400 balanced midpoint inputs;
continuous_1000: archived reused 1,000-input transfer order.

## source_data/grid_predictions.csv

593381 predictions, including distinct probes; filter probe=native.
Rows: 32000. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `probe`: Evaluation stream; select native for native neural-output results.
- `index`: Archived zero-based row within the named evaluation/probe stream.
- `target`: Binary XOR target (0 or 1).
- `probability`: Archived decoded probability for target 1.
Observed `probe` values: hidden_events, input_events, native, raw_xy.

## source_data/grid_scores.csv

593387 combined five-arm native grid seed summaries.
Rows: 25. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `accuracy`: Correct classification fraction [0,1] in seed score tables.
- `ce`: Mean binary cross-entropy, natural logarithms.
- `auc`: Area under the ROC curve.
- `recall0`: Class-0 recall fraction.
- `recall1`: Class-1 recall fraction.

## source_data/implementation_parameters.csv

Frozen Methods parameters and original source-map references.
Rows: 146. Columns:

- `category`: Parameter category.
- `parameter`: Implementation parameter name.
- `value`: Frozen implementation parameter value or formula.
- `unit`: Parameter unit.
- `scope`: Applicable study or component.
- `source_ref`: Original implementation-source-map ID and one-based line reference.
- `evidence_status`: Original evidence qualification; not upgraded by packaging.
- `notes`: Original parameter interpretation/caveat.

## source_data/paired_contrasts.csv

Derived paired-seed summaries and exact sign-flip statistics.
Rows: 15. Columns:

- `task`: grid, continuous, or feedback analysis.
- `contrast`: Signed contrast label.
- `metric`: Metric name; accuracy_gain_pp is percentage points; ce_reduction is positive benefit.
- `n`: Number of paired seeds contributing to the statistic.
- `mean`: Across-seed mean; aggregate accuracy/recall values are percentages.
- `sd`: Across-seed sample SD (ddof=1).
- `low`: Lower 95% Student-t interval endpoint.
- `high`: Upper 95% Student-t interval endpoint.
- `positive`: Number of seeds with positive signed contrast.
- `p_exact`: Exact two-sided paired sign-flip P value (five-seed minimum 0.0625).
Observed `metric` values: accuracy_gain_pp, ce_interaction, ce_reduction.

## source_data/paired_contrasts_per_seed.csv

Derived individual paired contrasts.
Rows: 70. Columns:

- `task`: grid, continuous, or feedback analysis.
- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `comparison`: Comparator to centered mode.
- `metric`: Metric name; accuracy_gain_pp is percentage points; ce_reduction is positive benefit.
- `value`: Per-seed contrast in the units stated by metric.
Observed `metric` values: accuracy_gain_pp, ce_reduction.

## source_data/probe_features.csv

Original frozen-replay feature table: 48,000 rows, 20 circuit-seed/condition
groups with 2,400 ordered inputs each. Values retain their original precision.

- `input1_event`, `input2_event`: input-population event rates (Hz), retained as exploratory features.
- `hidden1_event`, `hidden2_event`: hidden-population event rates (Hz), the two reported probe predictors.
- `seed`, `mode`: circuit replicate and allocation condition (0, 1, 4 or 5).
- `index`: zero-based replay input, 0--2399.
- `fit`: true for inputs 0--1999; false for the 400 grid scoring inputs.
- `target`: binary XOR label.

The averaging interval and original endpoint guards are specified in
`probe_resources/README.md` in Online Resource 3 and Supplementary Section S4.

## source_data/probe_models.json

Original 60 fitted-model records: five seeds, four conditions, three readouts.
Select `probe=hidden_events` for the 20 probes reported in the manuscript.
Other `probe` values (`raw_xy`, `input_events`) retain the original exploratory
records and are separate analyses.

- `seed`, `mode`, `probe`: model identifiers.
- `mean`, `scale`: two training-set StandardScaler means and scales.
- `coef`: one row of two logistic-regression coefficients on standardized features.
- `intercept`: logistic-regression intercept for class 1.

The first 2,000 replay rows supply fitting data; the final 400 supply grid
evaluation. Neural weights stay frozen. Online Resource 3 includes original
monitor recordings and the standalone reconstruction script.

## source_data/provenance.json

Frozen original provenance records; not newly generated metadata.

## source_data/training_blocks.csv

593385 completed training-course block summaries.
Rows: 400. Columns:

- `seed`: Simulation seed; paired seeds, not individual inputs, are replicates.
- `mode`: 0 reference; 1 full tonic; 3 mean only; 4 centered; 5 centered reassigned.
- `stage`: Training stage; fresh-process restart restores weights, not all state.
- `end_example`: Training-presentation endpoint of the archived block.
- `pre`: Block-mean pre-teaching cross-entropy.
- `post`: Block-mean post-teaching cross-entropy.
