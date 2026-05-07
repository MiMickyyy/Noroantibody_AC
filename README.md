# Noroantibody_AC: Norovirus Nanobody Pipeline + 2D Cellular Automaton Companion Project

## Abstract
This repository is the companion package that converts an existing Norovirus nanobody redesign campaign into a two-layer BIEN225 project. The first layer is the original structural design pipeline: hotspot-guided RFdiffusion backbone generation, ProteinMPNN sequence design, RF2 surrogate filtering, and AF3-guided post hoc interpretation through Stage 9. The second layer is a lightweight local 2D time-dependent cellular automaton (CA) built directly on top of those completed design results. The CA does not replace the molecular pipeline. Instead, it coarse-grains the final project logic into an interpretable surface-recognition model that can be run entirely on a local laptop.

The key design principle is continuity. WT remains the stability reference, but the strongest designed candidates do not simply become WT. Instead, they favor an alternative interface pattern whose later optimization is strongly shaped by CDR1-related local support. This repository packages both the pipeline foundation and the CA layer needed to study that transition.

## Repository Scope
This repository includes two connected layers.

### Layer 1: curated Norovirus pipeline foundation
Included here in lightweight form:
- stage orchestration scripts
- hotspot and phase configuration files
- target-preparation helpers
- RF2 / ProteinMPNN / RFdiffusion wrappers
- AF3 post-analysis helper scripts
- compact documentation of the pipeline’s Stage 9 endpoint

This is **not** a raw cloud-output mirror. Large AF3 folders, third-party model weights, and VM-scale phase directories are intentionally excluded.

### Layer 2: BIEN225 cellular automaton layer
Included here in executable local form:
- CA-ready patch-class definitions
- candidate summary and parameter initialization tables
- hand-built first-pass antigen patch layout
- preliminary CA simulator
- Prompt C refined final-stage CA simulator and figures

## Biological Problem Framing
The molecular campaign asked: which redesign logic can preserve or improve binding to the Norovirus P-domain dimer?

The CA layer asks a coarser question: if the antigen surface is represented as a small set of patch classes, how do WT and later designed candidates differ in where they stabilize occupancy, how compactly they organize around the alternative core, and how sensitive that behavior is to local support logic?

This repository therefore supports both:
- a structural-design narrative, and
- a local-rule spatial-pattern narrative suitable for BIEN225.

## Fixed Candidate Set for the CA Project
The CA layer uses the final three-candidate comparison framework established from the Stage 9 results:
- `WT`: WT-like stability reference
- `spg3_024`: broader alternative-pose comparator
- `p9c_052 / spg1_020`: compact alternative-pose candidate

`Test1` is kept only as an optional internal historical benchmark in the CA input tables and is not part of the main comparison experiments.

## High-Level Scientific Takeaways Carried Into the CA Layer
1. WT remains the most mature stability reference.
2. The designed family does not simply recover WT geometry.
3. CDR1-related local support becomes the late-stage mechanistic differentiator.
4. `p9c_052` behaves more like a compact support-coupled alternative-core design, whereas `spg3_024` behaves more broadly.

## Repository Layout
```text
.
├── ca_noro/                     # local BIEN225 CA module
│   ├── configs/
│   ├── data/
│   ├── outputs/
│   ├── src/ca_noro/
│   ├── run_preliminary.py
│   └── run_final.py
├── data/
│   ├── configs/
│   ├── maps/
│   ├── processed/
│   ├── raw/
│   └── target/
├── docs/
├── scripts/
├── README.md
├── environment.yml
└── requirements.txt
```

## What the CA Layer Actually Implements
The CA module is a 2D time-dependent finite-surface cellular automaton with:
- five dynamic states
  - `background`
  - `open`
  - `transient_contact`
  - `stabilized_contact`
  - `refractory_blocked`
- Moore-neighborhood local rules
- non-periodic boundaries by default
- patch-specific binding logic
- candidate-specific support coupling, persistence, and noise behavior

Patch classes are intentionally minimal and fixed:
- `background_non_epitope`
- `wt_core_patch`
- `wt_support_patch`
- `alt_core_patch`
- `alt_support_patch`
- `alt_rim_support_patch`

## Local Setup
### Pipeline-side environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### CA-side environment
```bash
python3 -m venv ca_noro/.venv
source ca_noro/.venv/bin/activate
pip install -r ca_noro/requirements.txt
```

## Running the CA Layer
### Preliminary package
```bash
cd /path/to/Noroantibody_AC
source ca_noro/.venv/bin/activate
python ca_noro/run_preliminary.py
```

### Final refined package (Prompt C)
```bash
cd /path/to/Noroantibody_AC
source ca_noro/.venv/bin/activate
python ca_noro/run_final.py
```

Final CA outputs are written to:
- `ca_noro/outputs/final/figures/`
- `ca_noro/outputs/final/tables/`

## Prompt C Final-Stage CA Package
The refined CA layer includes:
- finite non-periodic boundaries by default
- sharper support-ablation experiments
- stronger compactness metrics
- targeted support and noise sweeps
- final report-ready figures and summary tables

Particularly useful outputs:
- `ca_noro/outputs/final/tables/final_candidate_comparison.csv`
- `ca_noro/outputs/final/tables/support_dependence_delta_summary.csv`
- `ca_noro/outputs/final/figures/support_ablation_summary.png`
- `ca_noro/outputs/final/figures/final_candidate_summary.png`

## Relationship to the Original Pipeline Repository
This repository is the **combined companion package**.

If you only want the structural-design pipeline and not the BIEN225 CA layer, use the original repository:
- [Noroantibody](https://github.com/MiMickyyy/Noroantibody)

If you want the course-project version that bridges the pipeline into a local cellular automaton framework, use this repository:
- [Noroantibody_AC](https://github.com/MiMickyyy/Noroantibody_AC)

## Practical Reproducibility Notes
- This package is intentionally curated rather than exhaustive.
- It keeps the code, configs, lightweight derived inputs, and CA outputs that matter for understanding and extending the project.
- It omits large raw AF3 folders, cloud phase outputs, and third-party model-weight payloads.
- The project logic remains tied to the real Norovirus work through Stage 9.

## One-Sentence Project Summary
> Noroantibody_AC packages a Norovirus nanobody redesign campaign and its BIEN225 cellular automaton extension into one reproducible, interpretable repository in which WT serves as the stability reference and later designed candidates are compared as broader versus more compact alternative-pose solutions shaped by CDR1-related local support.
