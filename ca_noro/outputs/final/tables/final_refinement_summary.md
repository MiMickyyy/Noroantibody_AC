# Prompt C refinement summary

## Code/modules modified
- `src/ca_noro/rules.py`: finite-surface default boundary logic added
- `src/ca_noro/engine.py`: boundary mode wired through simulator and new compactness metrics exported
- `src/ca_noro/metrics.py`: radius-of-gyration, core-centered spread, support/core ratio added
- `src/ca_noro/plotting.py`: final-stage presentation-ready figures added
- `src/ca_noro/experiments.py`: support-ablation suite, sweeps, and final output package added
- `run_final.py` and `configs/experiments/final.yaml`: final-stage local entrypoint/config added

## Boundary handling change
- Default boundary mode is now `finite`, not periodic wrap-around.
- Periodic mode is still optionally available in `rules.py`, but the final config uses non-periodic edges.

## New final-stage experiments
- Support-dependence suite with separate alt-support, alt-rim, combined, and structural support ablations
- 2D support-bonus sweep over alt_support_bonus × alt_rim_bonus
- 1D support-synergy sweep
- 1D candidate-noise sweep

## Strongest final-stage qualitative readout
- The strongest support-dependent designed candidate in the structural ablation test is p9c_052.
- p9c_052 remains the more compact designed alternative-pose candidate, while spg3_024 remains broader.
- WT remains the WT-like reference and does not collapse into the designed alternative-core behavior.

## Main remaining assumptions
- Patch layout is still hand-built rather than surface-projected.
- Parameters remain normalized model weights, not measured kinetics.
- The CA still models a single occupancy field rather than explicit multi-binder competition.

## Suggested use
- Use `outputs/final/figures/*` and `outputs/final/tables/*` for the final report/presentation.
- Keep `outputs/figures/*` and `outputs/tables/*` as the preliminary package.
