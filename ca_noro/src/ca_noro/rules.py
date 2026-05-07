from __future__ import annotations

import numpy as np


def moore_neighbor_sum(mask: np.ndarray, boundary_mode: str = 'finite') -> np.ndarray:
    total = np.zeros_like(mask, dtype=np.int16)
    if boundary_mode == 'periodic':
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                total += np.roll(np.roll(mask, dr, axis=0), dc, axis=1)
        return total

    if boundary_mode != 'finite':
        raise ValueError(f'Unsupported boundary_mode: {boundary_mode}')

    n_rows, n_cols = mask.shape
    padded = np.pad(mask, 1, mode='constant')
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            total += padded[1 + dr:1 + dr + n_rows, 1 + dc:1 + dc + n_cols]
    return total


def uniform_perturbation(rng: np.random.Generator, shape, scale: float) -> np.ndarray:
    return (rng.random(shape) - 0.5) * 2.0 * scale


def compute_support_bonus(
    patch_codes: np.ndarray,
    stable_mask: np.ndarray,
    code_lookup: dict,
    global_params: dict,
    candidate_support_synergy: float,
    boundary_mode: str = 'finite',
) -> np.ndarray:
    stable = stable_mask.astype(np.int8)
    counts = {}
    for patch_name, patch_code in code_lookup.items():
        counts[patch_name] = moore_neighbor_sum(
            stable * (patch_codes == patch_code).astype(np.int8),
            boundary_mode=boundary_mode,
        )

    bonus = np.zeros_like(patch_codes, dtype=float)
    same_patch_bonus = global_params['same_patch_bonus']

    for patch_name, patch_code in code_lookup.items():
        bonus += (patch_codes == patch_code) * (same_patch_bonus * counts[patch_name])

    wt_core = code_lookup['wt_core_patch']
    wt_support = code_lookup['wt_support_patch']
    alt_core = code_lookup['alt_core_patch']
    alt_support = code_lookup['alt_support_patch']
    alt_rim = code_lookup['alt_rim_support_patch']

    bonus += (patch_codes == wt_core) * (global_params['wt_support_bonus'] * counts['wt_support_patch'])
    bonus += (patch_codes == wt_support) * (0.08 * counts['wt_core_patch'])
    bonus += (patch_codes == alt_core) * (
        global_params['alt_support_bonus'] * counts['alt_support_patch'] +
        global_params['alt_rim_bonus'] * counts['alt_rim_support_patch']
    )
    bonus += (patch_codes == alt_support) * (0.10 * counts['alt_core_patch'])
    bonus += (patch_codes == alt_rim) * (0.12 * counts['alt_core_patch'])
    return candidate_support_synergy * bonus
