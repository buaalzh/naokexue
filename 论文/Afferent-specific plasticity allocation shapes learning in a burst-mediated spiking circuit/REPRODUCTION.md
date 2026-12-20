# Reproducing figures, tables and the native execution check

Article: Afferent-specific plasticity allocation shapes learning in a burst-mediated spiking circuit
Journal: Cognitive Neurodynamics
Authors: Zehan Luo and Binghui Guo
Correspondence: Binghui Guo, School of Artificial Intelligence, Beihang University, Beijing, China; guobinghui@buaa.edu.cn

Extract Online Resource 3 (`ESM_3.zip`) into a new writable directory. Commands
below run from that directory. Keep the original archive for checksum checking.

## 1. Reconstruct the reported figures and tables

The following Python package versions were used for the reconstruction check:

```text
python -m pip install numpy==1.26.3 pandas==2.3.2 scipy==1.13.1 matplotlib==3.9.4 scikit-learn==1.6.1
python code/build_figures.py
```

The current figure and probe reconstruction was checked with Python 3.9.5.
These versions describe the reconstruction environment, rather than an inferred
historical fitting environment. The script reads bundled `source_data/` files, writes
the four main figures and the supplementary diagnostic figure under `figures/`,
and regenerates aggregate, paired-contrast, per-seed contrast and interaction
tables. It also writes geometry-check records under `qa/`. Matplotlib supplies
the DejaVu Sans font. This operation uses the reported data, without rerunning
the neural simulations.

### Reconstruct the hidden-state probe

```sh
python code/reproduce_hidden_probe.py --output probe-check
```

This offline check verifies and reads the 40 bundled original monitor files,
reconstructs the two hidden-population event-rate features, and refits all
20 reported hidden-state logistic probes. Each scaler and classifier uses the
first 2,000 replay inputs; scoring uses the following 400 grid inputs. It checks
the recovered features, archived scaler and coefficients, individual predicted
probabilities and accuracy against the supplied records. Neural simulation
weights are unchanged. See `probe_resources/README.md` for the exact time window,
solver settings and resource provenance; `release_checks/probe_result.json`
records the reconstruction outcome.

## 2. Build and run the minimal native check

`native_check/native_smoke.py` assembles the simulator from the included source
trees and study overlay. It requires Linux, a C++ compiler, CMake, Open MPI,
Boost development libraries and Python 3.10+. A container recipe is included:

```sh
docker build -t cnd-native-check -f native_check/Dockerfile native_check
docker run --rm --network none --cpus 2 --memory 4g \
  --mount type=bind,source="$PWD",target=/resource,readonly \
  --mount type=bind,source="$PWD/check-output",target=/check \
  cnd-native-check python3 /resource/native_check/native_smoke.py \
  --resource /resource --output /check
```

Create the empty `check-output` directory before the `docker run` command.
Docker downloads public operating-system and build dependencies while building
the image; the native execution check runs with networking disabled. On an
equipped Linux host, the equivalent command is:

```sh
python3 native_check/native_smoke.py --resource . --output check-output
```

Use a fresh output directory for each attempt. The check retains 500 neurons
per population, seed 65301, an 8-s presentation, a 2-s rate trace and the
study's allocation coefficient. It uses the first balanced block of four
training inputs and four grid inputs. It covers reference and centered
training, centered weight-only restart, and frozen evaluation after restore.
Assertions check finite outputs, decoder cross-entropy, weight ranges, exact
weight preservation during frozen evaluation and successful learning updates.

The shortened sequence is an execution check rather than a performance
experiment. Its generated scores are separate from every manuscript table.
`native_check/VALIDATION.md` records the actual outcome and tested environment.
`native_check/result.json` records commands, source hashes and checks; build
and linking logs identify the newly built executable. This current build does
not identify the library bytes used by the historical experiment binaries.

## 3. Source assembly and the full experimental schedule

The automated check copies `reproducibility_snapshot/upstream/auryn` and
`upstream/spikingburstprop` into its working directory, applies the recorded
`observed_worktree/auryn` compatibility overlay and `patched_burstprop` study
overlay, and builds `sim_xor`. Its compiler and linker arguments are explicit
in the script and captured in the validation record. Inherited licenses remain
with their source files.

For the published schedule, use the complete 2,000-row `inputs/train.txt` and
400-row `inputs/grid.txt`, the five seeds 65301--65305, and the archived
condition-specific protocols. Stage 2 restores the six final weight arrays
from stage 1, with `--resume-learning 1 --freeze-hidden 0`, and uses another
2,000 presentations. The same native options used by the check are retained.
The retained launch records specify the matching `--N 500 --durex 8 --alpha 2`
and allocation coefficient. Their `historical_archive/` prefixes identify
provenance rather than executable paths. Use the included native-check script
as the portable source-assembly and command-line example.

Final replay evaluations and continuous-input variants use their separately
identified source overlays under `reproducibility_snapshot/variants/`; assemble
each in its own upstream copy. The protocols and successful replay launch
record specify their endpoint. A weight-only restart restores weights, while
membrane, trace and random-number state are initialized in the new process.
Historical checkpoints and binaries are outside this source package; rerunning
the full schedule creates new checkpoints. Complete historical run recovery
is distinct from both the short native check and figure/table reconstruction.

## Integrity and licensing

Before execution, verify `SHA256SUMS.txt` in the fresh extraction. Reconstruction
will rewrite derived tables; retain the original archive for comparison.
`DATA_DICTIONARY.md` defines the numerical files, units and replication units.
`reproducibility_snapshot/DEPENDENCIES.md` records historical source provenance;
`native_check/VALIDATION.md` records the current build. See `LICENSES.md` for
the separate terms of inherited code and author-owned materials.

`PORTABLE_METADATA.json` identifies metadata copies whose private path prefixes
or process identifiers were removed. Numerical tables, input arrays and
simulator source bytes are preserved. Original source identifiers and random
seeds are retained for matching parameters, protocols and paired results.
