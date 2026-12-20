# Online Resource 3: Code and reproducibility

Article: Afferent-specific plasticity allocation shapes learning in a burst-mediated spiking circuit
Journal: Cognitive Neurodynamics
Authors: Zehan Luo and Binghui Guo
Corresponding author: Binghui Guo
Affiliation: School of Artificial Intelligence, Beihang University, Beijing, China
Email: guobinghui@buaa.edu.cn


## Getting started

Read `REPRODUCTION.md` first. It provides commands for rebuilding the figures
and tables, assembling the native simulator from the included sources, and
running a short build-and-execution check. Extract this archive into a new
writable directory before running the scripts.
The hidden-state probe can also be reconstructed from the included original
monitor recordings using `code/reproduce_hidden_probe.py`.

## Contents

- `code/`: analysis, plotting and panel-alignment scripts.
- `source_data/` and `inputs/`: the corresponding numerical tables and inputs.
- `probe_resources/`: compressed original monitor recordings, checksums and the
  complete hidden-state probe fitting specification.
- `release_checks/`: current figure/table and hidden-state probe validation.
- `reproducibility_snapshot/upstream/`: inherited source trees and licenses.
- `reproducibility_snapshot/patched_burstprop/`: the study-specific source overlay.
- `reproducibility_snapshot/variants/`: separately identified evaluator variants.
- `reproducibility_snapshot/protocols/` and `launch_examples/`: archived protocols
  and launch records; the reproduction guide supplies portable commands.
- `reproducibility_snapshot/DEPENDENCIES.md`: dependency and source provenance.
- `native_check/`: the portable minimal-check script, container recipe and
  current validation record, when present.

`PACKAGE_MANIFEST.json` identifies origins and SHA-256 digests;
`SHA256SUMS.txt` covers every other member. Historical records retain their
original identifiers. The build check and published experiment results have
separate provenance, described in the reproduction guide. `LICENSES.md`
specifies the scope of the inherited licenses and the author-owned materials.
