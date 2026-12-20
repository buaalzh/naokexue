# Reconstruction checks for this artwork and resource revision

The hidden-state probe check reconstructs features from the 40 original monitor
recordings and fits all 20 reported classifiers. `probe_result.json` and
`probe_scores.csv` record the outcome. Each classifier uses 2,000 fitting inputs
and 400 grid inputs. See `REPRODUCTION.md` for the executable command.

The figure revision changes presentation, with all circuit seeds and numerical
observations retained. The figures use embedded vector text, a common condition
palette, raw observations and explicitly defined uncertainty. Panel geometry,
minimum text size and text collisions were checked at the exported size; the
manuscript was also inspected after placement at 160 mm. Three detected
text/fill contacts in Figure 1 are mathematical overbars within the formulas.
The other figure collision checks produced no warnings.

`native_check/VALIDATION.md` is the retained earlier Linux simulator build and
execution record. The current revision leaves simulator sources, input arrays,
native-check script and container recipe unchanged. Its earlier figure check
describes the previous artwork edition; current figure and probe reconstruction
are recorded separately here. The manuscript's numerical results are unchanged.
