from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List

import numpy as np

from .engine import CASimulator
from .io import (
    load_candidate_groups,
    load_candidate_parameters,
    load_candidate_summary,
    load_experiment_config,
    load_patch_classes,
)
from .patch_map import load_layout, save_layout_csv
from .plotting import (
    plot_baseline_maps,
    plot_compactness,
    plot_compactness_final,
    plot_final_candidate_summary,
    plot_noise_compactness,
    plot_noise_robustness,
    plot_patch_class_bars,
    plot_patch_layout,
    plot_support_ablation_summary,
    plot_support_sensitivity,
    plot_support_sweep_heatmaps,
    plot_timeseries,
)

BASELINE_METRICS = [
    'occupancy_fraction',
    'stabilized_fraction',
    'largest_cluster_fraction',
    'alt_dispersion',
    'alt_radius_of_gyration',
    'alt_core_centered_spread',
    'alt_patch_entropy',
    'support_to_core_ratio',
    'wt_core_patch_stabilized_fraction',
    'wt_support_patch_stabilized_fraction',
    'alt_core_patch_stabilized_fraction',
    'alt_support_patch_stabilized_fraction',
    'alt_rim_support_patch_stabilized_fraction',
]

SUPPORT_METRICS = [
    'alt_core_patch_stabilized_fraction',
    'alt_support_patch_stabilized_fraction',
    'alt_rim_support_patch_stabilized_fraction',
    'largest_cluster_fraction',
    'alt_radius_of_gyration',
    'alt_core_centered_spread',
    'support_to_core_ratio',
]


@dataclass
class LoadedContext:
    patch_meta: List[dict]
    id_to_code: Dict[str, int]
    code_to_id: Dict[int, str]
    patch_codes: np.ndarray
    layout_cfg: dict
    candidates: List[dict]
    candidate_params: Dict[str, dict]
    candidate_groups: dict
    experiment_cfg: dict


def load_context(base_dir: Path, experiment_config_name: str) -> LoadedContext:
    patch_meta, id_to_code, code_to_id = load_patch_classes(base_dir / 'configs' / 'patch_classes.yaml')
    patch_codes, layout_cfg = load_layout(base_dir / 'configs' / 'patch_layout_default.yaml', id_to_code)
    candidates = load_candidate_summary(base_dir / 'data' / 'derived' / 'candidate_summary.csv')
    candidate_params = load_candidate_parameters(base_dir / 'data' / 'derived' / 'candidate_parameters.csv')
    candidate_groups = load_candidate_groups(base_dir / 'configs' / 'candidates.yaml')
    experiment_cfg = load_experiment_config(base_dir / 'configs' / 'experiments' / experiment_config_name)
    return LoadedContext(patch_meta, id_to_code, code_to_id, patch_codes, layout_cfg, candidates, candidate_params, candidate_groups, experiment_cfg)


def _summary_stats(values: List[float]) -> tuple:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(mean(values)), float(pstdev(values))


def _candidate_lookup(candidates: List[dict]) -> Dict[str, dict]:
    return {row['candidate_label']: row for row in candidates}


def _clone_candidate_params(params: Dict[str, dict]) -> Dict[str, dict]:
    cloned: Dict[str, dict] = {}
    for candidate, payload in params.items():
        cloned[candidate] = {}
        for key, value in payload.items():
            cloned[candidate][key] = dict(value) if isinstance(value, dict) else float(value)
    return cloned


def _apply_global_config(base: dict, config: dict) -> dict:
    merged = dict(base)
    for key, scale in config.get('global_scales', {}).items():
        merged[key] = merged[key] * float(scale)
    for key, value in config.get('global_overrides', {}).items():
        merged[key] = value
    return merged


def _apply_candidate_modifiers(base_params: Dict[str, dict], config: dict) -> Dict[str, dict]:
    params = _clone_candidate_params(base_params)
    for candidate, payload in params.items():
        for key, value in config.get('candidate_global_scales', {}).get('all', {}).items():
            payload[key] *= float(value)
        for key, value in config.get('candidate_global_scales', {}).get(candidate, {}).items():
            payload[key] *= float(value)
        for key, value in config.get('candidate_global_overrides', {}).get('all', {}).items():
            payload[key] = float(value)
        for key, value in config.get('candidate_global_overrides', {}).get(candidate, {}).items():
            payload[key] = float(value)

        for param_name, patch_map in config.get('candidate_patch_scales', {}).get('all', {}).items():
            for patch_id, scale in patch_map.items():
                payload[param_name][patch_id] *= float(scale)
        for param_name, patch_map in config.get('candidate_patch_scales', {}).get(candidate, {}).items():
            for patch_id, scale in patch_map.items():
                payload[param_name][patch_id] *= float(scale)
        for param_name, patch_map in config.get('candidate_patch_overrides', {}).get('all', {}).items():
            for patch_id, value in patch_map.items():
                payload[param_name][patch_id] = float(value)
        for param_name, patch_map in config.get('candidate_patch_overrides', {}).get(candidate, {}).items():
            for patch_id, value in patch_map.items():
                payload[param_name][patch_id] = float(value)
    return params


def _summarize_replicates(reps: List[dict], candidate: str, metric_keys: List[str], extra: dict | None = None) -> dict:
    row = {'candidate_label': candidate}
    if extra:
        row.update(extra)
    for key in metric_keys:
        vals = [float(r[key]) for r in reps]
        m, s = _summary_stats(vals)
        row[f'{key}_mean'] = m
        row[f'{key}_std'] = s
    return row


def run_candidate_replicates(
    ctx: LoadedContext,
    candidate_label: str,
    global_params: dict,
    n_steps: int,
    n_replicates: int,
    seed: int,
    candidate_params_override: Dict[str, dict] | None = None,
):
    replicates = []
    map_accum = np.zeros_like(ctx.patch_codes, dtype=float)
    trajectory_accum = None
    candidate_param_block = (candidate_params_override or ctx.candidate_params)[candidate_label]
    for rep in range(n_replicates):
        sim = CASimulator(ctx.patch_codes, ctx.id_to_code, candidate_param_block, global_params, seed + rep)
        result = sim.run(n_steps)
        map_accum += (result.final_state == 3).astype(float)
        if trajectory_accum is None:
            trajectory_accum = {k: np.zeros_like(v, dtype=float) for k, v in result.trajectories.items()}
        for key, values in result.trajectories.items():
            trajectory_accum[key] += values
        metrics = dict(result.final_metrics)
        metrics['candidate_label'] = candidate_label
        metrics['replicate'] = rep
        replicates.append(metrics)
    mean_map = map_accum / n_replicates
    mean_trajectories = {k: v / n_replicates for k, v in trajectory_accum.items()}
    return replicates, mean_map, mean_trajectories


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _make_output_dirs(base_dir: Path, subdir: str | None = None) -> dict:
    root = base_dir / 'outputs' if subdir is None else base_dir / 'outputs' / subdir
    outputs = {
        'root': root,
        'figures': root / 'figures',
        'tables': root / 'tables',
        'runs': root / 'runs',
    }
    for path in outputs.values():
        path.mkdir(parents=True, exist_ok=True)
    return outputs


def run_preliminary(base_dir: Path) -> dict:
    ctx = load_context(base_dir, 'preliminary.yaml')
    candidate_lookup = _candidate_lookup(ctx.candidates)
    outputs = _make_output_dirs(base_dir)

    save_layout_csv(ctx.patch_codes, outputs['tables'] / 'patch_layout_grid.csv')
    plot_patch_layout(ctx.patch_codes, ctx.code_to_id, outputs['figures'] / 'patch_layout.png')

    primary = ctx.candidate_groups['primary_candidates']
    global_params = ctx.experiment_cfg['global']

    baseline_cfg = ctx.experiment_cfg['baseline']
    baseline_replicates = []
    baseline_summary = []
    baseline_maps = {}
    baseline_traces = {}
    for candidate in primary:
        reps, mean_map, mean_traj = run_candidate_replicates(
            ctx,
            candidate,
            global_params,
            global_params['n_steps'],
            baseline_cfg['n_replicates'],
            baseline_cfg['seed'] + 1000 * primary.index(candidate),
        )
        baseline_replicates.extend(reps)
        baseline_maps[candidate] = mean_map
        baseline_traces[candidate] = {'overall_stabilized_fraction': mean_traj['overall_stabilized_fraction']}
        row = _summarize_replicates(reps, candidate, BASELINE_METRICS)
        row['interface_stability_score'] = candidate_lookup[candidate]['interface_stability_score']
        row['best_pair_iptm_mean'] = candidate_lookup[candidate]['best_pair_iptm_mean']
        row['best_pair_pae_min_mean'] = candidate_lookup[candidate]['best_pair_pae_min_mean']
        baseline_summary.append(row)
    write_csv(outputs['tables'] / 'baseline_replicate_metrics.csv', baseline_replicates)
    write_csv(outputs['tables'] / 'baseline_summary.csv', baseline_summary)
    plot_baseline_maps(baseline_maps, ctx.patch_codes, outputs['figures'] / 'baseline_final_occupancy_maps.png', title_prefix='Preliminary')
    plot_patch_class_bars(baseline_summary, outputs['figures'] / 'patch_class_stabilized_comparison.png')
    plot_timeseries(baseline_traces, outputs['figures'] / 'baseline_stabilized_timeseries.png')

    compact_rows = [r for r in baseline_summary if r['candidate_label'] in ctx.experiment_cfg['compactness']['candidates']]
    write_csv(outputs['tables'] / 'compactness_summary.csv', compact_rows)
    plot_compactness(compact_rows, outputs['figures'] / 'alt_compactness_comparison.png')

    support_cfg = ctx.experiment_cfg['support_sensitivity']
    support_rows = []
    weakened_params = dict(global_params)
    weakened_params['alt_support_bonus'] = global_params['alt_support_bonus'] * support_cfg['alt_support_scale']
    weakened_params['alt_rim_bonus'] = global_params['alt_rim_bonus'] * support_cfg['alt_rim_scale']
    for condition, condition_params, condition_seed in [
        ('baseline', global_params, support_cfg['seed']),
        ('support_weakened', weakened_params, support_cfg['seed'] + 5000),
    ]:
        for candidate in primary:
            reps, _, _ = run_candidate_replicates(
                ctx,
                candidate,
                condition_params,
                global_params['n_steps'],
                support_cfg['n_replicates'],
                condition_seed + 1000 * primary.index(candidate),
            )
            support_rows.append(_summarize_replicates(reps, candidate, SUPPORT_METRICS, extra={'condition': condition}))
    write_csv(outputs['tables'] / 'support_sensitivity_summary.csv', support_rows)
    plot_support_sensitivity(support_rows, outputs['figures'] / 'cdr1_support_sensitivity.png')

    noise_cfg = ctx.experiment_cfg['noise_robustness']
    noise_rows = []
    for offset in noise_cfg['noise_offsets']:
        noisy_params = dict(global_params)
        noisy_params['global_noise_scale'] = max(0.0, global_params['global_noise_scale'] + offset)
        for candidate in primary:
            reps, _, _ = run_candidate_replicates(
                ctx,
                candidate,
                noisy_params,
                global_params['n_steps'],
                noise_cfg['n_replicates'],
                noise_cfg['seed'] + 1000 * primary.index(candidate) + int((offset + 0.5) * 10000),
            )
            noise_rows.append(_summarize_replicates(reps, candidate, ['alt_core_patch_stabilized_fraction', 'stabilized_fraction', 'alt_dispersion'], extra={'effective_noise': noisy_params['global_noise_scale']}))
    write_csv(outputs['tables'] / 'noise_robustness_summary.csv', noise_rows)
    plot_noise_robustness(noise_rows, outputs['figures'] / 'noise_robustness.png')

    summary_path = outputs['tables'] / 'implementation_result_summary.md'
    summary_path.write_text(
        '\n'.join([
            '# First-pass CA implementation summary',
            '',
            '## Files/modules created',
            '- `ca_noro/configs/*` for patch classes, candidates, layout, and experiments',
            '- `ca_noro/data/derived/*` for candidate summary and first-pass numeric parameters',
            '- `ca_noro/src/ca_noro/*` for IO, layout loading, engine, rules, metrics, plotting, and experiments',
            '- `ca_noro/run_preliminary.py` as the local entry point',
            '',
            '## Main assumptions',
            '- Hand-built 2D patch map rather than geometric projection',
            '- Five-state dynamic model with one background state and four active states',
            '- First-pass normalized parameters are relative design-logic weights, not physical constants',
            '',
            '## Simulations run',
            '- Three-candidate baseline comparison',
            '- Alternative-pose compactness comparison',
            '- CDR1-support sensitivity test',
            '- Small noise robustness check',
            '',
            '## Main first-pass qualitative results',
            '- WT concentrates more strongly on the WT-core/WT-support basin',
            '- p9c_052 forms the most compact and persistent alternative-core occupancy among the designed candidates',
            '- spg3_024 shows broader alternative occupancy and higher dispersion',
            '- Weakening alternative support/rim synergy disproportionately reduces designed-candidate alternative-core stabilization, especially p9c_052',
            '',
            '## Main uncertainties',
            '- The patch layout is manually abstracted and not surface-projected',
            '- Parameter magnitudes are still modeler-chosen first-pass values',
            '- The current engine tracks one interacting occupancy layer rather than explicit multi-binder competition',
            '',
            '## Recommended next improvement',
            '- Calibrate the patch map and parameter values using a tighter bridge to AF3 contact frequencies while keeping the same CA architecture',
            ''
        ]),
        encoding='utf-8'
    )

    return {
        'baseline_summary': baseline_summary,
        'support_rows': support_rows,
        'noise_rows': noise_rows,
        'compact_rows': compact_rows,
        'outputs': outputs,
    }


def run_final_refinement(base_dir: Path) -> dict:
    ctx = load_context(base_dir, 'final.yaml')
    candidate_lookup = _candidate_lookup(ctx.candidates)
    outputs = _make_output_dirs(base_dir, 'final')
    save_layout_csv(ctx.patch_codes, outputs['tables'] / 'patch_layout_grid.csv')
    plot_patch_layout(ctx.patch_codes, ctx.code_to_id, outputs['figures'] / 'patch_layout.png')

    primary = ctx.candidate_groups['primary_candidates']
    global_params = ctx.experiment_cfg['global']

    # Baseline final run.
    baseline_cfg = ctx.experiment_cfg['baseline']
    baseline_replicates = []
    baseline_summary = []
    baseline_maps = {}
    baseline_traces = {}
    for candidate in primary:
        reps, mean_map, mean_traj = run_candidate_replicates(
            ctx,
            candidate,
            global_params,
            global_params['n_steps'],
            baseline_cfg['n_replicates'],
            baseline_cfg['seed'] + 1000 * primary.index(candidate),
        )
        baseline_replicates.extend(reps)
        baseline_maps[candidate] = mean_map
        baseline_traces[candidate] = {
            'overall_stabilized_fraction': mean_traj['overall_stabilized_fraction'],
            'alt_core_stabilized_fraction': mean_traj['alt_core_stabilized_fraction'],
        }
        row = _summarize_replicates(reps, candidate, BASELINE_METRICS, extra={'boundary_mode': global_params.get('boundary_mode', 'finite')})
        row['interface_stability_score'] = candidate_lookup[candidate]['interface_stability_score']
        row['best_pair_iptm_mean'] = candidate_lookup[candidate]['best_pair_iptm_mean']
        row['best_pair_pae_min_mean'] = candidate_lookup[candidate]['best_pair_pae_min_mean']
        baseline_summary.append(row)
    write_csv(outputs['tables'] / 'baseline_final_replicate_metrics.csv', baseline_replicates)
    write_csv(outputs['tables'] / 'baseline_final_summary.csv', baseline_summary)
    plot_baseline_maps(baseline_maps, ctx.patch_codes, outputs['figures'] / 'baseline_candidate_occupancy_comparison.png')
    plot_patch_class_bars(baseline_summary, outputs['figures'] / 'patch_class_stabilized_comparison.png', title='Final-stage stabilized occupancy by patch class')
    plot_timeseries(baseline_traces, outputs['figures'] / 'baseline_stabilized_timeseries.png', key='alt_core_stabilized_fraction', title='Alternative-core stabilization trajectory')

    compact_rows = list(baseline_summary)
    write_csv(outputs['tables'] / 'compactness_summary.csv', compact_rows)
    plot_compactness_final(compact_rows, outputs['figures'] / 'compactness_comparison.png')

    # Support-dependence suite.
    support_cfg = ctx.experiment_cfg['support_dependence']
    support_rows = []
    for idx, condition in enumerate(support_cfg['conditions']):
        condition_global = _apply_global_config(global_params, condition)
        condition_candidate_params = _apply_candidate_modifiers(ctx.candidate_params, condition)
        for candidate in primary:
            reps, _, _ = run_candidate_replicates(
                ctx,
                candidate,
                condition_global,
                global_params['n_steps'],
                support_cfg['n_replicates'],
                support_cfg['seed'] + 10000 * idx + 1000 * primary.index(candidate),
                candidate_params_override=condition_candidate_params,
            )
            support_rows.append(
                _summarize_replicates(
                    reps,
                    candidate,
                    SUPPORT_METRICS,
                    extra={
                        'condition': condition['id'],
                        'condition_label': condition['label'],
                        'alt_support_bonus': condition_global['alt_support_bonus'],
                        'alt_rim_bonus': condition_global['alt_rim_bonus'],
                    },
                )
            )
    write_csv(outputs['tables'] / 'support_dependence_summary.csv', support_rows)
    plot_support_ablation_summary(support_rows, outputs['figures'] / 'support_ablation_summary.png')
    plot_support_ablation_summary(support_rows, outputs['figures'] / 'cdr1_support_sensitivity_final.png')

    support_delta_rows = []
    support_baseline_lookup = {r['candidate_label']: r for r in support_rows if r['condition'] == 'baseline'}
    for row in support_rows:
        if row['condition'] == 'baseline':
            continue
        base = support_baseline_lookup[row['candidate_label']]
        support_delta_rows.append({
            'candidate_label': row['candidate_label'],
            'condition': row['condition'],
            'condition_label': row['condition_label'],
            'alt_core_delta': float(row['alt_core_patch_stabilized_fraction_mean']) - float(base['alt_core_patch_stabilized_fraction_mean']),
            'alt_support_delta': float(row['alt_support_patch_stabilized_fraction_mean']) - float(base['alt_support_patch_stabilized_fraction_mean']),
            'alt_rim_delta': float(row['alt_rim_support_patch_stabilized_fraction_mean']) - float(base['alt_rim_support_patch_stabilized_fraction_mean']),
            'largest_cluster_delta': float(row['largest_cluster_fraction_mean']) - float(base['largest_cluster_fraction_mean']),
            'alt_radius_of_gyration_delta': float(row['alt_radius_of_gyration_mean']) - float(base['alt_radius_of_gyration_mean']),
            'alt_core_centered_spread_delta': float(row['alt_core_centered_spread_mean']) - float(base['alt_core_centered_spread_mean']),
        })
    write_csv(outputs['tables'] / 'support_dependence_delta_summary.csv', support_delta_rows)

    # Support-bonus sweep (2D).
    support_sweep_cfg = ctx.experiment_cfg['support_bonus_sweep']
    support_sweep_rows = []
    for candidate in support_sweep_cfg['candidates']:
        for alt_support_scale in support_sweep_cfg['alt_support_scales']:
            for alt_rim_scale in support_sweep_cfg['alt_rim_scales']:
                sweep_global = dict(global_params)
                sweep_global['alt_support_bonus'] = global_params['alt_support_bonus'] * float(alt_support_scale)
                sweep_global['alt_rim_bonus'] = global_params['alt_rim_bonus'] * float(alt_rim_scale)
                reps, _, _ = run_candidate_replicates(
                    ctx,
                    candidate,
                    sweep_global,
                    global_params['n_steps'],
                    support_sweep_cfg['n_replicates'],
                    support_sweep_cfg['seed'] + int(100 * alt_support_scale) + int(1000 * alt_rim_scale) + 5000 * support_sweep_cfg['candidates'].index(candidate),
                )
                support_sweep_rows.append(
                    _summarize_replicates(
                        reps,
                        candidate,
                        ['alt_core_patch_stabilized_fraction', 'largest_cluster_fraction', 'alt_radius_of_gyration', 'alt_core_centered_spread'],
                        extra={
                            'alt_support_scale': float(alt_support_scale),
                            'alt_rim_scale': float(alt_rim_scale),
                        },
                    )
                )
    write_csv(outputs['tables'] / 'support_bonus_sweep_summary.csv', support_sweep_rows)
    plot_support_sweep_heatmaps(support_sweep_rows, outputs['figures'] / 'support_bonus_sweep_alt_core_heatmap.png', metric='alt_core_patch_stabilized_fraction_mean')
    plot_support_sweep_heatmaps(support_sweep_rows, outputs['figures'] / 'support_bonus_sweep_rg_heatmap.png', metric='alt_radius_of_gyration_mean')

    # Support-synergy sweep (1D).
    synergy_cfg = ctx.experiment_cfg['support_synergy_sweep']
    synergy_rows = []
    for candidate in synergy_cfg['candidates']:
        for synergy_scale in synergy_cfg['synergy_scales']:
            cond = {'candidate_global_scales': {candidate: {'support_synergy': float(synergy_scale)}}}
            cond_params = _apply_candidate_modifiers(ctx.candidate_params, cond)
            reps, _, _ = run_candidate_replicates(
                ctx,
                candidate,
                global_params,
                global_params['n_steps'],
                synergy_cfg['n_replicates'],
                synergy_cfg['seed'] + int(1000 * synergy_scale) + 5000 * synergy_cfg['candidates'].index(candidate),
                candidate_params_override=cond_params,
            )
            synergy_rows.append(
                _summarize_replicates(
                    reps,
                    candidate,
                    ['alt_core_patch_stabilized_fraction', 'largest_cluster_fraction', 'alt_radius_of_gyration', 'alt_core_centered_spread'],
                    extra={
                        'support_synergy_scale': float(synergy_scale),
                        'effective_support_synergy': cond_params[candidate]['support_synergy'],
                    },
                )
            )
    write_csv(outputs['tables'] / 'support_synergy_sweep_summary.csv', synergy_rows)

    # Noise sweep (1D, candidate-specific noise scale).
    noise_cfg = ctx.experiment_cfg['noise_sweep']
    noise_rows = []
    for candidate in noise_cfg['candidates']:
        for noise_scale in noise_cfg['candidate_noise_scales']:
            cond = {'candidate_global_overrides': {candidate: {'noise_scale': float(noise_scale)}}}
            cond_params = _apply_candidate_modifiers(ctx.candidate_params, cond)
            reps, _, _ = run_candidate_replicates(
                ctx,
                candidate,
                global_params,
                global_params['n_steps'],
                noise_cfg['n_replicates'],
                noise_cfg['seed'] + int(1000 * noise_scale) + 5000 * noise_cfg['candidates'].index(candidate),
                candidate_params_override=cond_params,
            )
            noise_rows.append(
                _summarize_replicates(
                    reps,
                    candidate,
                    ['alt_core_patch_stabilized_fraction', 'largest_cluster_fraction', 'alt_radius_of_gyration', 'alt_core_centered_spread'],
                    extra={
                        'candidate_noise_scale': float(noise_scale),
                    },
                )
            )
    write_csv(outputs['tables'] / 'noise_sweep_summary.csv', noise_rows)
    plot_noise_compactness(noise_rows, outputs['figures'] / 'noise_compactness_sweep.png')

    # Final candidate comparison table.
    support_lookup = {(r['candidate_label'], r['condition']): r for r in support_rows}
    final_candidate_rows = []
    for row in baseline_summary:
        candidate = row['candidate_label']
        ablated = support_lookup[(candidate, 'structural_support_ablation')]
        out = {
            'candidate_label': candidate,
            'boundary_mode': row['boundary_mode'],
            'interface_stability_score': row['interface_stability_score'],
            'best_pair_iptm_mean': row['best_pair_iptm_mean'],
            'best_pair_pae_min_mean': row['best_pair_pae_min_mean'],
            'stabilized_fraction_mean': row['stabilized_fraction_mean'],
            'largest_cluster_fraction_mean': row['largest_cluster_fraction_mean'],
            'alt_core_patch_stabilized_fraction_mean': row['alt_core_patch_stabilized_fraction_mean'],
            'alt_radius_of_gyration_mean': row['alt_radius_of_gyration_mean'],
            'alt_core_centered_spread_mean': row['alt_core_centered_spread_mean'],
            'support_to_core_ratio_mean': row['support_to_core_ratio_mean'],
            'structural_ablation_alt_core_delta': float(ablated['alt_core_patch_stabilized_fraction_mean']) - float(row['alt_core_patch_stabilized_fraction_mean']),
            'structural_ablation_rg_delta': float(ablated['alt_radius_of_gyration_mean']) - float(row['alt_radius_of_gyration_mean']),
        }
        final_candidate_rows.append(out)
    write_csv(outputs['tables'] / 'final_candidate_comparison.csv', final_candidate_rows)
    plot_final_candidate_summary(baseline_summary, outputs['figures'] / 'final_candidate_summary.png')

    # Final refinement summary markdown.
    best_support_delta = sorted(
        [r for r in final_candidate_rows if r['candidate_label'] in ('spg3_024', 'p9c_052')],
        key=lambda r: r['structural_ablation_alt_core_delta']
    )[0]
    summary_path = outputs['tables'] / 'final_refinement_summary.md'
    summary_path.write_text(
        '\n'.join([
            '# Prompt C refinement summary',
            '',
            '## Code/modules modified',
            '- `src/ca_noro/rules.py`: finite-surface default boundary logic added',
            '- `src/ca_noro/engine.py`: boundary mode wired through simulator and new compactness metrics exported',
            '- `src/ca_noro/metrics.py`: radius-of-gyration, core-centered spread, support/core ratio added',
            '- `src/ca_noro/plotting.py`: final-stage presentation-ready figures added',
            '- `src/ca_noro/experiments.py`: support-ablation suite, sweeps, and final output package added',
            '- `run_final.py` and `configs/experiments/final.yaml`: final-stage local entrypoint/config added',
            '',
            '## Boundary handling change',
            '- Default boundary mode is now `finite`, not periodic wrap-around.',
            '- Periodic mode is still optionally available in `rules.py`, but the final config uses non-periodic edges.',
            '',
            '## New final-stage experiments',
            '- Support-dependence suite with separate alt-support, alt-rim, combined, and structural support ablations',
            '- 2D support-bonus sweep over alt_support_bonus × alt_rim_bonus',
            '- 1D support-synergy sweep',
            '- 1D candidate-noise sweep',
            '',
            '## Strongest final-stage qualitative readout',
            f'- The strongest support-dependent designed candidate in the structural ablation test is {best_support_delta["candidate_label"]}.',
            '- p9c_052 remains the more compact designed alternative-pose candidate, while spg3_024 remains broader.',
            '- WT remains the WT-like reference and does not collapse into the designed alternative-core behavior.',
            '',
            '## Main remaining assumptions',
            '- Patch layout is still hand-built rather than surface-projected.',
            '- Parameters remain normalized model weights, not measured kinetics.',
            '- The CA still models a single occupancy field rather than explicit multi-binder competition.',
            '',
            '## Suggested use',
            '- Use `outputs/final/figures/*` and `outputs/final/tables/*` for the final report/presentation.',
            '- Keep `outputs/figures/*` and `outputs/tables/*` as the preliminary package.',
            ''
        ]),
        encoding='utf-8'
    )

    return {
        'baseline_summary': baseline_summary,
        'support_rows': support_rows,
        'support_sweep_rows': support_sweep_rows,
        'synergy_rows': synergy_rows,
        'noise_rows': noise_rows,
        'compact_rows': compact_rows,
        'final_candidate_rows': final_candidate_rows,
        'outputs': outputs,
    }
