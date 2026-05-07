from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .metrics import (
    occupancy_fraction,
    stabilized_fraction,
    patch_specific_stabilized_fraction,
    largest_cluster_fraction,
    alt_dispersion_metric,
    alt_patch_entropy,
    alt_radius_of_gyration,
    alt_core_centered_spread,
    support_to_core_ratio,
)
from .rules import moore_neighbor_sum, uniform_perturbation, compute_support_bonus
from .states import BACKGROUND, OPEN, TRANSIENT, STABILIZED, REFRACTORY


@dataclass
class SimulationResult:
    final_state: np.ndarray
    stable_mean_map: np.ndarray
    trajectories: Dict[str, np.ndarray]
    final_metrics: Dict[str, float]


class CASimulator:
    def __init__(self, patch_codes: np.ndarray, code_lookup: Dict[str, int], candidate_params: dict, global_params: dict, seed: int):
        self.patch_codes = patch_codes
        self.code_lookup = code_lookup
        self.params = candidate_params
        self.global_params = global_params
        self.boundary_mode = global_params.get('boundary_mode', 'finite')
        self.rng = np.random.default_rng(seed)
        self.binding_mask = patch_codes != code_lookup['background_non_epitope']
        self.state = np.where(self.binding_mask, OPEN, BACKGROUND).astype(np.int8)
        self.refractory_timer = np.zeros_like(self.state, dtype=np.int8)

    def _prob_noise(self):
        scale = self.global_params['global_noise_scale'] * self.params['noise_scale']
        return uniform_perturbation(self.rng, self.state.shape, scale)

    def step(self):
        occupied = np.isin(self.state, [TRANSIENT, STABILIZED])
        stable_mask = self.state == STABILIZED
        neighbor_occ = moore_neighbor_sum(occupied.astype(np.int8), boundary_mode=self.boundary_mode)
        support_bonus = compute_support_bonus(
            self.patch_codes,
            stable_mask,
            self.code_lookup,
            self.global_params,
            self.params['support_synergy'],
            boundary_mode=self.boundary_mode,
        )
        crowding = np.clip(neighbor_occ - self.global_params['crowding_threshold'], 0, None)
        steric_factor = np.clip(1.0 - self.global_params['steric_penalty'] * crowding, 0.10, 1.0)
        noise = self._prob_noise()

        next_state = self.state.copy()
        next_timer = np.maximum(self.refractory_timer - 1, 0)

        # Refractory handling.
        still_blocked = (self.state == REFRACTORY) & (next_timer > 0)
        reopen = (self.state == REFRACTORY) & (next_timer == 0)
        next_state[still_blocked] = REFRACTORY
        next_state[reopen] = OPEN

        # Open -> transient
        open_mask = self.state == OPEN
        bind_prob = np.zeros_like(noise, dtype=float)
        for patch_id, patch_value in self.params['bind_weight'].items():
            patch_code = self.code_lookup[patch_id]
            bind_prob[self.patch_codes == patch_code] = patch_value
        bind_prob = np.clip(bind_prob * steric_factor + noise, 0.0, 0.98)
        open_draw = self.rng.random(self.state.shape)
        next_state[open_mask & (open_draw < bind_prob) & self.binding_mask] = TRANSIENT

        # Transient -> stabilized / refractory / remain transient
        transient_mask = self.state == TRANSIENT
        stabilize_prob = np.zeros_like(noise, dtype=float)
        for patch_id, patch_value in self.params['stabilize_weight'].items():
            patch_code = self.code_lookup[patch_id]
            stabilize_prob[self.patch_codes == patch_code] = patch_value
        stabilize_prob = np.clip(stabilize_prob + support_bonus - 0.5 * self.global_params['steric_penalty'] * crowding + noise, 0.0, 0.995)
        stabilize_draw = self.rng.random(self.state.shape)
        stabilize_hit = transient_mask & (stabilize_draw < stabilize_prob)
        next_state[stabilize_hit] = STABILIZED

        decay_draw = self.rng.random(self.state.shape)
        decay_prob = np.clip(self.params['transient_decay'] + 0.04 * crowding, 0.0, 0.95)
        decay_hit = transient_mask & (~stabilize_hit) & (decay_draw < decay_prob)
        next_state[decay_hit] = REFRACTORY
        next_timer[decay_hit] = self.global_params['refractory_steps']
        remain_transient = transient_mask & (~stabilize_hit) & (~decay_hit)
        next_state[remain_transient] = TRANSIENT

        # Stabilized -> stay or refractory
        stable_prob = np.clip(self.params['persistence'] + 0.5 * support_bonus - 0.35 * self.global_params['steric_penalty'] * crowding + noise, 0.0, 0.995)
        stable_draw = self.rng.random(self.state.shape)
        stay_stable = stable_mask & (stable_draw < stable_prob)
        drop_stable = stable_mask & (~stay_stable)
        next_state[stay_stable] = STABILIZED
        next_state[drop_stable] = REFRACTORY
        next_timer[drop_stable] = self.global_params['refractory_steps']

        self.state = next_state
        self.refractory_timer = next_timer

    def run(self, n_steps: int) -> SimulationResult:
        stable_map_accum = np.zeros_like(self.state, dtype=float)
        overall_occ = np.zeros(n_steps + 1, dtype=float)
        overall_stable = np.zeros(n_steps + 1, dtype=float)
        alt_core_stable = np.zeros(n_steps + 1, dtype=float)

        overall_occ[0] = occupancy_fraction(self.state, self.binding_mask)
        overall_stable[0] = stabilized_fraction(self.state, self.binding_mask)
        alt_core_mask = self.patch_codes == self.code_lookup['alt_core_patch']
        alt_core_stable[0] = float(((self.state == STABILIZED) & alt_core_mask).sum()) / max(1, int(alt_core_mask.sum()))

        for step in range(1, n_steps + 1):
            self.step()
            stable_mask = self.state == STABILIZED
            stable_map_accum += stable_mask.astype(float)
            overall_occ[step] = occupancy_fraction(self.state, self.binding_mask)
            overall_stable[step] = stabilized_fraction(self.state, self.binding_mask)
            alt_core_stable[step] = float((stable_mask & alt_core_mask).sum()) / max(1, int(alt_core_mask.sum()))

        final_metrics = {
            'occupancy_fraction': occupancy_fraction(self.state, self.binding_mask),
            'stabilized_fraction': stabilized_fraction(self.state, self.binding_mask),
            'largest_cluster_fraction': largest_cluster_fraction(self.state, self.binding_mask),
            'alt_dispersion': alt_dispersion_metric(self.state, self.patch_codes, self.code_lookup),
            'alt_radius_of_gyration': alt_radius_of_gyration(self.state, self.patch_codes, self.code_lookup),
            'alt_core_centered_spread': alt_core_centered_spread(self.state, self.patch_codes, self.code_lookup),
            'alt_patch_entropy': alt_patch_entropy(self.state, self.patch_codes, self.code_lookup),
            'support_to_core_ratio': support_to_core_ratio(self.state, self.patch_codes, self.code_lookup),
        }
        for patch_id, value in patch_specific_stabilized_fraction(self.state, self.patch_codes, {v: k for k, v in self.code_lookup.items()}).items():
            final_metrics[f'{patch_id}_stabilized_fraction'] = value

        trajectories = {
            'overall_occupancy_fraction': overall_occ,
            'overall_stabilized_fraction': overall_stable,
            'alt_core_stabilized_fraction': alt_core_stable,
        }
        return SimulationResult(
            final_state=self.state.copy(),
            stable_mean_map=stable_map_accum / n_steps,
            trajectories=trajectories,
            final_metrics=final_metrics,
        )
