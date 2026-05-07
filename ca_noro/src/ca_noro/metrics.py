from __future__ import annotations

from collections import deque
from typing import Dict, List

import numpy as np

from .states import TRANSIENT, STABILIZED


def occupancy_fraction(state: np.ndarray, binding_mask: np.ndarray) -> float:
    occupied = np.isin(state, [TRANSIENT, STABILIZED])
    denom = max(1, int(binding_mask.sum()))
    return float((occupied & binding_mask).sum()) / denom


def stabilized_fraction(state: np.ndarray, binding_mask: np.ndarray) -> float:
    denom = max(1, int(binding_mask.sum()))
    return float(((state == STABILIZED) & binding_mask).sum()) / denom


def patch_specific_stabilized_fraction(state: np.ndarray, patch_codes: np.ndarray, code_to_id: Dict[int, str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    stable = state == STABILIZED
    for code, patch_id in code_to_id.items():
        if patch_id == 'background_non_epitope':
            continue
        class_mask = patch_codes == code
        denom = max(1, int(class_mask.sum()))
        out[patch_id] = float((stable & class_mask).sum()) / denom
    return out


def largest_cluster_fraction(state: np.ndarray, binding_mask: np.ndarray) -> float:
    mask = (state == STABILIZED) & binding_mask
    total = int(mask.sum())
    if total == 0:
        return 0.0
    visited = np.zeros_like(mask, dtype=bool)
    best = 0
    n_rows, n_cols = mask.shape
    for r in range(n_rows):
        for c in range(n_cols):
            if not mask[r, c] or visited[r, c]:
                continue
            q = deque([(r, c)])
            visited[r, c] = True
            size = 0
            while q:
                rr, cc = q.popleft()
                size += 1
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < n_rows and 0 <= nc < n_cols and mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            q.append((nr, nc))
            best = max(best, size)
    return float(best) / total


def alt_dispersion_metric(state: np.ndarray, patch_codes: np.ndarray, id_to_code: Dict[str, int]) -> float:
    alt_codes = [id_to_code['alt_core_patch'], id_to_code['alt_support_patch'], id_to_code['alt_rim_support_patch']]
    mask = (state == STABILIZED) & np.isin(patch_codes, alt_codes)
    points = np.argwhere(mask)
    if len(points) <= 1:
        return 0.0
    centroid = points.mean(axis=0)
    sq = ((points - centroid) ** 2).sum(axis=1).mean()
    norm = patch_codes.shape[0] ** 2 + patch_codes.shape[1] ** 2
    return float(sq / max(1.0, norm))


def alt_radius_of_gyration(state: np.ndarray, patch_codes: np.ndarray, id_to_code: Dict[str, int]) -> float:
    alt_codes = [id_to_code['alt_core_patch'], id_to_code['alt_support_patch'], id_to_code['alt_rim_support_patch']]
    mask = (state == STABILIZED) & np.isin(patch_codes, alt_codes)
    points = np.argwhere(mask)
    if len(points) <= 1:
        return 0.0
    centroid = points.mean(axis=0)
    sq_dist = ((points - centroid) ** 2).sum(axis=1)
    radius = np.sqrt(sq_dist.mean())
    diag = float(np.hypot(*patch_codes.shape))
    return float(radius / max(1.0, diag))


def alt_core_centered_spread(state: np.ndarray, patch_codes: np.ndarray, id_to_code: Dict[str, int]) -> float:
    alt_codes = [id_to_code['alt_core_patch'], id_to_code['alt_support_patch'], id_to_code['alt_rim_support_patch']]
    stable_alt = (state == STABILIZED) & np.isin(patch_codes, alt_codes)
    points = np.argwhere(stable_alt)
    if len(points) == 0:
        return 0.0
    alt_core_points = np.argwhere(patch_codes == id_to_code['alt_core_patch'])
    if len(alt_core_points) == 0:
        return 0.0
    core_centroid = alt_core_points.mean(axis=0)
    dist = np.sqrt(((points - core_centroid) ** 2).sum(axis=1)).mean()
    diag = float(np.hypot(*patch_codes.shape))
    return float(dist / max(1.0, diag))


def alt_patch_entropy(state: np.ndarray, patch_codes: np.ndarray, id_to_code: Dict[str, int]) -> float:
    stable = state == STABILIZED
    classes = ['alt_core_patch', 'alt_support_patch', 'alt_rim_support_patch']
    counts: List[int] = []
    for cls in classes:
        counts.append(int((stable & (patch_codes == id_to_code[cls])).sum()))
    total = sum(counts)
    if total == 0:
        return 0.0
    p = np.array(counts, dtype=float) / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def support_to_core_ratio(state: np.ndarray, patch_codes: np.ndarray, id_to_code: Dict[str, int]) -> float:
    stable = state == STABILIZED
    core = int((stable & (patch_codes == id_to_code['alt_core_patch'])).sum())
    support = int((stable & (patch_codes == id_to_code['alt_support_patch'])).sum())
    rim = int((stable & (patch_codes == id_to_code['alt_rim_support_patch'])).sum())
    return float((support + rim) / max(1, core))
