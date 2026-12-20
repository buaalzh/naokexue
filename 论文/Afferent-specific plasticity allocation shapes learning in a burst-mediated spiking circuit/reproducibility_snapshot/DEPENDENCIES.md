# Dependencies and Provenance

The adjacent dependency_manifest.json separates live source observations, recorded build refs,
recorded binary digests and byte-checked patched sources. No binary binding is inferred.

- spikingburstprop: observed HEAD `a8ff7ca77924b026f9680be5f73420fe20de5e5f`; recorded commit match: True; tracked working changes: 0.
- auryn: observed HEAD `4a757b0f366d01d5b23002e77dc05ced33c42ea3`; recorded commit match: True; tracked working changes: 1.

Upstream Git blobs are exported separately from present-day working-tree overlays.
Original licenses, patched notices, frozen protocols and original provenance are preserved.
New metadata uses project-relative paths; old history is explicitly labeled, not rewritten.

The portable snapshot manifest covers the original frozen selection; PACKAGE_MANIFEST.json
inside each ZIP inventories all additions and all other payloads.

Observed packaging Python: 3.9.5 (Windows).
- numpy: 1.26.3
- pandas: 2.3.2
- scipy: 1.13.1
- matplotlib: 3.9.4
- scikit-learn: 1.6.1

These are observed installed versions, not a certified historical environment or tested lockfile.
Historical dependency-install log lists: boost-cpp 1.85.0, cmake 3.31.8, make 4.4.1, openmpi 5.0.10. It is not a final-run build attestation. See the JSON for the log digest.

## Historical Binding Limitation

Historical executable-to-inherited-library binding remains unresolved: recorded commits, source hashes and executable hashes do not establish the exact linked Auryn/Boost/MPI bytes, compiler versions/flags or RNG/topology equivalence for the historical runs. Historical executable/library bytes were not rehashed. The packaging script itself performs no native build or simulation. See native_check/VALIDATION.md for the separately executed current source-build and minimal execution check when included.

## Use

ESM_2.zip is Online Resource 2 (all current source_data plus three archived inputs).
ESM_3.zip is Online Resource 3 (current plotting code/data and bounded native sources).
Read REPRODUCTION.md, DATA_DICTIONARY.md and LICENSES.md inside ESM_3.zip.
Author-owned code/data licenses: MIT / CC BY 4.0, with explicit file scope in LICENSES.md; inherited licenses remain unchanged.

Rerun after any parent figure-code change from the project root:

```text
python paper_rewriting_output/prepare_reproducibility.py
```
Only this dependency pair and ESM_2.zip/ESM_3.zip are generated on disk.
