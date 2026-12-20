# Native source-build and minimal execution validation

Article: Afferent-specific plasticity allocation shapes learning in a burst-mediated spiking circuit
Journal: Cognitive Neurodynamics
Authors: Zehan Luo and Binghui Guo
Correspondence: Binghui Guo, School of Artificial Intelligence, Beihang University, Beijing, China; guobinghui@buaa.edu.cn

Date: 2026-10-26. Outcome: **PASS**.

## Tested environment

- Linux x86-64 in a local Ubuntu 22.04 container; base-image digest is pinned in `Dockerfile`.
- GCC/G++ 11.4.0, CMake 3.22.1, Boost 1.74.0, Open MPI 4.1.2.
- Single-rank native execution; container limit of two CPUs and 4 GiB RAM.
- Network disabled for source compilation and simulation after dependency installation.
- Exact installed package versions: `packages.txt`; compiler/link commands: `result.json`.
- Image identifier: `container_identity.json`; binary digest: `result.json`.

The build used the supplied Auryn and spikingburstprop source trees, the already
recorded Auryn compatibility overlay, and `patched_burstprop`. Scientific source
files were unchanged during this check. CMake and Boost emitted deprecation
warnings; configuration, library compilation and simulator linking completed
with exit code zero.

## Native checks completed

| Check | Scope | Outcome |
|---|---|---|
| Reference training | Mode 0; four training and four evaluation inputs | PASS |
| Centered training | Mode 4; the same seed and ordered inputs | PASS |
| Weight-only restart | Restore six centered weight arrays, then train on four inputs | PASS |
| Frozen evaluation | Restore the restarted weights and evaluate four inputs | PASS |
| Numerical outputs | Finite event rates, probabilities, training losses and evaluation cross-entropies | PASS |
| Decoder consistency | Recomputed binary cross-entropy matches emitted values | PASS |
| Checkpoint restore | All six restored arrays match their saved source arrays | PASS |
| Frozen weights | Before/after evaluation arrays are byte-identical in every run | PASS |
| Active update path | Centered/reference hidden weights differ; restarted training changes weights | PASS |
| Weight validity | Every saved weight is finite and lies in [0,1] | PASS |
| Source integrity | All supplied snapshot files remain unchanged | PASS |

Every run retains 500 neurons per population, seed 65301, the 8-s presentation,
2-s rate-trace time constant and allocation coefficient 0.01982292762365659.
Only the input count is shortened to one balanced block. These short-run
outputs validate execution paths and are excluded from the manuscript's
scientific results. The source package's `REPRODUCTION.md` gives the execution
commands and distinguishes this check from the full two-stage schedule.

## Figure and table reconstruction

A fresh extraction regenerated all five figure PDFs with identical rendered
pixels at 144 dpi and regenerated all four derived CSV tables byte-for-byte.
The 17 original source-data files remain unchanged. Details are recorded in
`plot_rebuild_checks.json`. This reconstruction used Python 3.10.18 and the
package versions listed in `REPRODUCTION.md`.

## Interpretation

This record establishes a working build and short training/restore/evaluation
path for the included sources in the specified current environment. The
published multi-seed, full-length experiments retain their original provenance.
Recovering their exact historical executable/library bytes is a separate task;
this check neither replaces their results nor assigns historical binary identity
to the newly built simulator.

The base image is pinned, and installed packages are recorded. A future Docker
build obtains the packages then available from the Ubuntu repositories; the
current image identifier is recorded for comparison. The image and binaries
have not been publicly uploaded.
