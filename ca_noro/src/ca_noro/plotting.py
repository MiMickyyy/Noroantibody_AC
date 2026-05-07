from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

PATCH_COLORS = {
    'background_non_epitope': '#f4f4f4',
    'wt_core_patch': '#2b6cb0',
    'wt_support_patch': '#90cdf4',
    'alt_core_patch': '#c53030',
    'alt_support_patch': '#f6ad55',
    'alt_rim_support_patch': '#805ad5',
}

CANDIDATE_COLORS = {
    'WT': '#2b6cb0',
    'spg3_024': '#dd6b20',
    'p9c_052': '#c53030',
    'Test1': '#805ad5',
}


def _make_patch_cmap(code_to_id):
    from matplotlib.colors import ListedColormap

    colors = [PATCH_COLORS[code_to_id[i]] for i in sorted(code_to_id)]
    return ListedColormap(colors)


def _overlay_patch_boundaries(ax, patch_codes: np.ndarray, color: str = 'white', lw: float = 0.5, alpha: float = 0.45) -> None:
    levels = np.arange(patch_codes.min() + 0.5, patch_codes.max() + 0.5, 1.0)
    if len(levels) > 0:
        ax.contour(patch_codes, levels=levels, colors=color, linewidths=lw, alpha=alpha, origin='upper')


def _pretty_patch_label(key: str) -> str:
    return key.replace('_patch', '').replace('_', ' ').title()


def plot_patch_layout(patch_codes: np.ndarray, code_to_id: Dict[int, str], outpath: Path) -> None:
    cmap = _make_patch_cmap(code_to_id)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.imshow(patch_codes, cmap=cmap, interpolation='nearest', origin='upper')
    _overlay_patch_boundaries(ax, patch_codes, color='black', lw=0.55, alpha=0.30)
    ax.set_title('Hand-built antigen patch layout for the Norovirus CA layer')
    ax.set_xticks([])
    ax.set_yticks([])
    handles = []
    for code in sorted(code_to_id):
        patch_id = code_to_id[code]
        handles.append(
            plt.Line2D([0], [0], marker='s', color='w', label=_pretty_patch_label(patch_id), markerfacecolor=PATCH_COLORS[patch_id], markersize=10)
        )
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def plot_baseline_maps(mean_maps: Dict[str, np.ndarray], patch_codes: np.ndarray, outpath: Path, title_prefix: str = 'Final-stage') -> None:
    candidates = list(mean_maps)
    fig, axes = plt.subplots(1, len(candidates), figsize=(5.1 * len(candidates), 4.2), constrained_layout=True)
    if len(candidates) == 1:
        axes = [axes]
    vmax = max(float(m.max()) for m in mean_maps.values())
    for ax, cand in zip(axes, candidates):
        im = ax.imshow(mean_maps[cand], cmap='magma', vmin=0.0, vmax=max(vmax, 1e-6), origin='upper')
        _overlay_patch_boundaries(ax, patch_codes)
        ax.set_title(f'{cand}\nmean stabilized occupancy')
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f'{title_prefix} candidate occupancy comparison', y=1.02, fontsize=13)
    fig.colorbar(im, ax=axes, shrink=0.86, label='Mean stabilized occupancy')
    fig.savefig(outpath, dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_patch_class_bars(summary_rows: List[dict], outpath: Path, title: str = 'Baseline stabilized occupancy by patch class') -> None:
    candidates = [r['candidate_label'] for r in summary_rows]
    patch_keys = [
        'wt_core_patch_stabilized_fraction_mean',
        'wt_support_patch_stabilized_fraction_mean',
        'alt_core_patch_stabilized_fraction_mean',
        'alt_support_patch_stabilized_fraction_mean',
        'alt_rim_support_patch_stabilized_fraction_mean',
    ]
    labels = ['WT core', 'WT support', 'Alt core', 'Alt support', 'Alt rim']
    data = np.array([[float(r[k]) for k in patch_keys] for r in summary_rows])
    x = np.arange(len(candidates))
    width = 0.15
    fig, ax = plt.subplots(figsize=(10, 5.2))
    palette = ['#2b6cb0', '#90cdf4', '#c53030', '#f6ad55', '#805ad5']
    for idx, label in enumerate(labels):
        ax.bar(x + (idx - 2) * width, data[:, idx], width=width, label=label, color=palette[idx])
    ax.set_xticks(x)
    ax.set_xticklabels(candidates)
    ax.set_ylabel('Stabilized occupancy fraction')
    ax.set_title(title)
    ax.legend(frameon=False, ncol=3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def plot_support_sensitivity(rows: List[dict], outpath: Path) -> None:
    candidates = sorted(set(r['candidate_label'] for r in rows))
    baseline = [float(next(r['alt_core_patch_stabilized_fraction_mean'] for r in rows if r['candidate_label'] == c and r['condition'] == 'baseline')) for c in candidates]
    perturbed = [float(next(r['alt_core_patch_stabilized_fraction_mean'] for r in rows if r['candidate_label'] == c and r['condition'] == 'support_weakened')) for c in candidates]
    x = np.arange(len(candidates))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, baseline, width=width, label='baseline')
    ax.bar(x + width / 2, perturbed, width=width, label='support weakened')
    ax.set_xticks(x)
    ax.set_xticklabels(candidates)
    ax.set_ylabel('Alt-core stabilized occupancy fraction')
    ax.set_title('CDR1-support sensitivity test')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def plot_compactness(rows: List[dict], outpath: Path) -> None:
    candidates = [r['candidate_label'] for r in rows]
    values = [float(r['alt_dispersion_mean']) for r in rows]
    errors = [float(r['alt_dispersion_std']) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(candidates, values, yerr=errors, capsize=5, color=[CANDIDATE_COLORS.get(c, '#999999') for c in candidates])
    ax.set_ylabel('Alternative-patch dispersion')
    ax.set_title('Alternative-pose compactness comparison')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def plot_timeseries(traces: Dict[str, dict], outpath: Path, key: str = 'overall_stabilized_fraction', title: str = 'Baseline stabilized occupancy trajectory') -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for candidate, payload in traces.items():
        ax.plot(payload[key], label=candidate, color=CANDIDATE_COLORS.get(candidate))
    ax.set_xlabel('Step')
    ax.set_ylabel(key.replace('_', ' '))
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def plot_noise_robustness(rows: List[dict], outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    candidates = sorted(set(r['candidate_label'] for r in rows))
    for cand in candidates:
        cand_rows = sorted((r for r in rows if r['candidate_label'] == cand), key=lambda r: float(r['effective_noise']))
        xs = [float(r['effective_noise']) for r in cand_rows]
        ys = [float(r['alt_core_patch_stabilized_fraction_mean']) for r in cand_rows]
        ax.plot(xs, ys, marker='o', label=cand, color=CANDIDATE_COLORS.get(cand))
    ax.set_xlabel('Effective noise scale')
    ax.set_ylabel('Alt-core stabilized occupancy fraction')
    ax.set_title('Noise robustness sanity check')
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


def plot_support_ablation_summary(rows: List[dict], outpath: Path) -> None:
    condition_order = [
        'baseline',
        'alt_support_bonus_reduced',
        'alt_rim_bonus_reduced',
        'combined_support_reduced',
        'structural_support_ablation',
    ]
    condition_labels = {
        'baseline': 'Baseline',
        'alt_support_bonus_reduced': 'Alt support\nreduced',
        'alt_rim_bonus_reduced': 'Alt rim\nreduced',
        'combined_support_reduced': 'Combined\nreduction',
        'structural_support_ablation': 'Structural\nablation',
    }
    candidates = ['WT', 'spg3_024', 'p9c_052']
    metrics = [
        ('alt_core_patch_stabilized_fraction_mean', 'Alt-core stabilized'),
        ('largest_cluster_fraction_mean', 'Largest cluster fraction'),
        ('alt_radius_of_gyration_mean', 'Alt radius of gyration'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), sharex=True, constrained_layout=True)
    x = np.arange(len(condition_order))
    for ax, (metric, ylabel) in zip(axes, metrics):
        for cand in candidates:
            vals = []
            for cond in condition_order:
                row = next(r for r in rows if r['candidate_label'] == cand and r['condition'] == cond)
                vals.append(float(row[metric]))
            ax.plot(x, vals, marker='o', linewidth=2, label=cand, color=CANDIDATE_COLORS.get(cand))
        ax.set_xticks(x)
        ax.set_xticklabels([condition_labels[c] for c in condition_order], rotation=18)
        ax.set_ylabel(ylabel)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_title('Support dependence: alt-core stabilization')
    axes[1].set_title('Support dependence: cluster coherence')
    axes[2].set_title('Support dependence: geometric compactness')
    axes[0].legend(frameon=False, loc='best')
    fig.savefig(outpath, dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_compactness_final(rows: List[dict], outpath: Path) -> None:
    candidates = [r['candidate_label'] for r in rows]
    rg = [float(r['alt_radius_of_gyration_mean']) for r in rows]
    spread = [float(r['alt_core_centered_spread_mean']) for r in rows]
    cluster = [float(r['largest_cluster_fraction_mean']) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), constrained_layout=True)
    colors = [CANDIDATE_COLORS.get(c, '#999999') for c in candidates]
    axes[0].bar(candidates, rg, color=colors)
    axes[0].set_title('Radius of gyration')
    axes[0].set_ylabel('Normalized distance')
    axes[1].bar(candidates, spread, color=colors)
    axes[1].set_title('Core-centered spread')
    axes[2].bar(candidates, cluster, color=colors)
    axes[2].set_title('Largest cluster fraction')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Alternative-pose compactness metrics', y=1.02)
    fig.savefig(outpath, dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_support_sweep_heatmaps(rows: List[dict], outpath: Path, metric: str = 'alt_core_patch_stabilized_fraction_mean') -> None:
    candidates = [c for c in ['spg3_024', 'p9c_052'] if any(r['candidate_label'] == c for r in rows)]
    sx = sorted({float(r['alt_support_scale']) for r in rows})
    sy = sorted({float(r['alt_rim_scale']) for r in rows})
    fig, axes = plt.subplots(1, len(candidates), figsize=(6 * len(candidates), 4.8), constrained_layout=True)
    if len(candidates) == 1:
        axes = [axes]
    for ax, cand in zip(axes, candidates):
        mat = np.zeros((len(sy), len(sx)), dtype=float)
        for i, ry in enumerate(sy):
            for j, rx in enumerate(sx):
                row = next(r for r in rows if r['candidate_label'] == cand and float(r['alt_support_scale']) == rx and float(r['alt_rim_scale']) == ry)
                mat[i, j] = float(row[metric])
        im = ax.imshow(mat, origin='lower', cmap='viridis', aspect='auto')
        ax.set_xticks(np.arange(len(sx)))
        ax.set_xticklabels([f'{v:.2f}' for v in sx])
        ax.set_yticks(np.arange(len(sy)))
        ax.set_yticklabels([f'{v:.2f}' for v in sy])
        ax.set_xlabel('alt_support_bonus scale')
        ax.set_ylabel('alt_rim_bonus scale')
        ax.set_title(f'{cand}\n{metric.replace("_mean", "").replace("_", " ")}')
        fig.colorbar(im, ax=ax, shrink=0.86)
    fig.savefig(outpath, dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_noise_compactness(rows: List[dict], outpath: Path) -> None:
    candidates = sorted(set(r['candidate_label'] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    for cand in candidates:
        cand_rows = sorted((r for r in rows if r['candidate_label'] == cand), key=lambda r: float(r['candidate_noise_scale']))
        xs = [float(r['candidate_noise_scale']) for r in cand_rows]
        axes[0].plot(xs, [float(r['alt_core_patch_stabilized_fraction_mean']) for r in cand_rows], marker='o', label=cand, color=CANDIDATE_COLORS.get(cand))
        axes[1].plot(xs, [float(r['alt_radius_of_gyration_mean']) for r in cand_rows], marker='o', label=cand, color=CANDIDATE_COLORS.get(cand))
    axes[0].set_xlabel('Candidate noise scale')
    axes[0].set_ylabel('Alt-core stabilized occupancy')
    axes[0].set_title('Noise vs alternative-core stabilization')
    axes[1].set_xlabel('Candidate noise scale')
    axes[1].set_ylabel('Alt radius of gyration')
    axes[1].set_title('Noise vs compactness')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.savefig(outpath, dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_final_candidate_summary(rows: List[dict], outpath: Path) -> None:
    candidates = [r['candidate_label'] for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.5), constrained_layout=True)
    metrics = [
        ('stabilized_fraction_mean', 'Overall stabilized'),
        ('largest_cluster_fraction_mean', 'Largest cluster fraction'),
        ('alt_core_patch_stabilized_fraction_mean', 'Alt-core stabilized'),
        ('alt_radius_of_gyration_mean', 'Alt radius of gyration'),
    ]
    colors = [CANDIDATE_COLORS.get(c, '#999999') for c in candidates]
    for ax, (metric, title) in zip(axes, metrics):
        vals = [float(r[metric]) for r in rows]
        ax.bar(candidates, vals, color=colors)
        ax.set_title(title)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Final-stage candidate comparison', y=1.03)
    fig.savefig(outpath, dpi=220, bbox_inches='tight')
    plt.close(fig)
