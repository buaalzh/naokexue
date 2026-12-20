# One missing component at the confirmed native budget

Research question: is the native benefit obtainable from nonspecific positive
plasticity alone, or does relative afferent allocation provide an advantage?
The existing full update decomposes exactly, at a common state before clipping,
as delta*v = delta*mean(v)*1 + delta*(v-mean(v)). Learning trajectories do not
add linearly. No claim that component norms are matched.

Add only existing mode3 (mean-only). Reuse completed593381 modes0/1/4/5,
not rerun them. Five paired seeds65301-65305, same input/order, initialization,
delta.01982292762365659, N500,durex8,alpha2,2000+2000 matched joint-training
restart and original frozen2400 replay. A oddseeds3chains; N evenseeds2chains.
No new data, readout fitting, calibration, strength/budget tuning or extra seed.
This is a missing-arm extension selected after the other results, not a wholly
prospective five-arm experiment or independent replication.

Primary comparison: centered versus mean-only native CE on final400grid.
Prespecified practical support: centered CE reduction>=.02 with>=4/5 positive.
Report accuracy, AUC, both class recalls, all seeds, mean/SD/paired t95CI and
exactsignflip. Do not replace CE with a favorable secondary endpoint. Report
mean-only versus reference/full, regardless of outcome. n5 minimum exact
two-sided p=.0625, no significance claim. Keep prior native gates unchanged.

If supported, relative allocation outperforms isolated common-mode addition
in this matched setup; this is not new subtractive-normalization theory.
If not, retain native gains but do not elevate relative allocation over a
nonspecific increment. No follow-up tuning to rescue this comparison.

Earlier593355 mean-only was harmful in a fixed-corner two-seed experiment;
that result is retained, not treated as proof for this continuous-input native
4000-example schedule. This extension answers the latter question, not repeats
the former. Earlier XNOR failures remain; no longer XNOR retraining here.

Implementation: reuse existing compiled381training/368replay, no C++ edits.
Pin binary/source/data/template hashes. Unit-check existing mean/full/center
kernel identities. Real four-example mode3 preflight must be finite; matched
restart restores all six arrays and changes hidden/output weights. Frozen
replay must have empty training cost and unchanged weights. Compare preflight
numerics across both hosts. Training launch only after both PASS, with no
existing workers. Preserve failures and never overwrite running sources.
