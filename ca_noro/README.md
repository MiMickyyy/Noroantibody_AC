# Norovirus BIEN225 CA Layer

This directory contains the first-pass local 2D time-dependent cellular automaton layer
built on top of the existing Norovirus nanobody design results through Stage 9.

## Local environment

```bash
cd /Users/mickysmacbookpro/Downloads/Norovirus
source ca_noro/.venv/bin/activate
python ca_noro/run_preliminary.py
python ca_noro/run_final.py
```

## Main inputs
- `data/derived/candidate_summary.csv`
- `data/derived/candidate_parameters.csv`
- `configs/patch_classes.yaml`
- `configs/patch_layout_default.yaml`
- `configs/experiments/preliminary.yaml`
- `configs/experiments/final.yaml`

## Main outputs
- `outputs/figures/`
- `outputs/tables/`
- `outputs/runs/`
- `outputs/final/figures/`
- `outputs/final/tables/`
- `outputs/final/runs/`
