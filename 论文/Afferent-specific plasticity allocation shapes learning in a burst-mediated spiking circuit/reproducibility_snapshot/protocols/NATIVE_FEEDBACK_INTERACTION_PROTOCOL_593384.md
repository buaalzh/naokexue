# Native learning x teaching-associated feedback

Frozen following593381/383 positives. Primary question: does live teaching-window
feedback enhance the centered native-output CE benefit at the fixed2000+2000
matched restart budget? This extends593370's shorter-budget representation
experiment, not a rescue of an unsuccessful endpoint.

Reuse completed live reference/centered arms from593381, seeds65301-65305.
Add only ten chains: same seeds x modes0/4, free-feedback-reference=1 in both
training stages. Same initialization, data/order, N500, duration8, alpha2,
delta.01982292762365659, two2000 stages with identical matched weight restart.
No parameter search or extra seed. Reuse exact593381 executable/source per host.

The intervention replays prior .8s free-phase bursts in the .8s teaching window
on all four output-to-hidden connections. Both rate and timing change. Output
teacher and output plasticity remain, and previous teaching can affect state.
It is neither label removal nor a rate-matched information-only intervention.

Final frozen evaluation: original2400 replay, native probabilities on last400
known grid points, matching593381 exactly. Primary per-seed CE interaction:
(CE_reference-CE_centered)_live - (CE_reference-CE_centered)_free.
Support if mean>.01 and at least4/5 positive. Accuracy interaction and all four
absolute accuracy/CE values are secondary, never alternative gates. Report seed
values, mean/SD, paired t95CI, exact two-sided sign-flip (n5minimum p=.0625).
Do not fit a new decoder or evaluate another input set in this protocol.

Preflight before training: command parity with parent except output paths/free
flag; flag0 mini cost/evaluation byte-identical to default; flag1 finite and
four-path recorded=emitted>0,blocked>0,windows=4; repeat for modes0/4. Mini
restart must restore all six arrays exactly and permit hidden/output updates.
Both hosts must pass identical mini checks with pinned parent hashes. In full
chains check2000 training rows,400 stage evaluation rows, all four feedback
counts, exact six-array restart,2400 frozen final rows and zero evaluation
updates. Old result files remain immutable. A6/N4 simulations; no duplicates.

A negative interaction does not erase native accuracy gains; it means this
intervention does not establish their enhancement by current teaching feedback.
A positive interaction is not unique biological proof, nor information-only
causality. No added epochs/seeds/control search to salvage this hypothesis.
No manuscript writing, scheduler, public release or purchases.
