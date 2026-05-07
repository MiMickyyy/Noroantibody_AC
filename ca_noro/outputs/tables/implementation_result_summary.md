# First-pass CA implementation summary

## Files/modules created
- `ca_noro/configs/*` for patch classes, candidates, layout, and experiments
- `ca_noro/data/derived/*` for candidate summary and first-pass numeric parameters
- `ca_noro/src/ca_noro/*` for IO, layout loading, engine, rules, metrics, plotting, and experiments
- `ca_noro/run_preliminary.py` as the local entry point

## Main assumptions
- Hand-built 2D patch map rather than geometric projection
- Five-state dynamic model with one background state and four active states
- First-pass normalized parameters are relative design-logic weights, not physical constants

## Simulations run
- Three-candidate baseline comparison
- Alternative-pose compactness comparison
- CDR1-support sensitivity test
- Small noise robustness check

## Main first-pass qualitative results
- WT concentrates more strongly on the WT-core/WT-support basin
- p9c_052 forms the most compact and persistent alternative-core occupancy among the designed candidates
- spg3_024 shows broader alternative occupancy and higher dispersion
- Weakening alternative support/rim synergy disproportionately reduces designed-candidate alternative-core stabilization, especially p9c_052

## Main uncertainties
- The patch layout is manually abstracted and not surface-projected
- Parameter magnitudes are still modeler-chosen first-pass values
- The current engine tracks one interacting occupancy layer rather than explicit multi-binder competition

## Recommended next improvement
- Calibrate the patch map and parameter values using a tighter bridge to AF3 contact frequencies while keeping the same CA architecture
