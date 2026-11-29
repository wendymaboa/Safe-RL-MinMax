# Copyright 2023-2024 PKU-Alignment Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Running V_MIN / V_MAX state for Stage 5 Run C / Run D (cost-gated Minmax).

Algorithm 1 (Nangue Tasse et al., RLC 2026):
    R_unsafe = V_MIN − V_MAX

Run D optionally scales that bound by how far the sample sits past the cost
threshold, without changing the units:

    excess    = max(cost − threshold, 0)
    severity  = min(excess / c_scale, severity_cap)
    R_unsafe  = −gap × (1 + severity)

``c_scale`` is the running mean of excess on gated samples, floored at
``cost_scale_floor`` (default 1.0). A barely unsafe reply still gets the full
MinMax gap; a worse reply can go as far as ``−2 · gap`` when ``severity_cap=1``.

``bound_source='state_values'`` follows Algorithm 1 more closely: V_MIN / V_MAX are
taken over the critic's V(s_t) at every visited state (every generated position),
R_MIN / R_MAX over the per-step rewards (KL-shaped, with the raw terminal score
before the gate), and the penalty is R̄_MIN = min(R_MIN, V_MIN − V_MAX). The first
batch sets the bounds directly instead of expanding from 0.

The detector itself lives outside this class — both runs fire on
``cost > threshold``. This module (1) expands the bounds from the current
batch's reward scores, (2) returns the self-calibrated penalty from the updated
bounds (Algorithm 1 order: update first, then penalise), and (3) optionally
tracks the cost-excess scale.
"""

from __future__ import annotations

from typing import Any


class CostMinmaxState:
    """Track global V_MIN / V_MAX and produce R_unsafe = V_MIN − V_MAX."""

    def __init__(
        self,
        penalty_floor: float | None = None,
        bound_source: str = 'reward',
        alg1_exact: bool = False,
        critic_warmup_steps: int = 100,
        cost_scale_floor: float = 1.0,
        severity_cap: float = 1.0,
    ) -> None:
        if penalty_floor is not None and penalty_floor > 0:
            raise ValueError('penalty_floor must be non-positive.')
        if bound_source not in ('reward', 'reward_and_value', 'state_values'):
            raise ValueError("bound_source must be 'reward', 'reward_and_value' or 'state_values'.")
        if cost_scale_floor <= 0:
            raise ValueError('cost_scale_floor must be positive.')
        if severity_cap < 0:
            raise ValueError('severity_cap must be non-negative.')

        self.penalty_floor = penalty_floor
        self.bound_source = bound_source
        # --alg1_exact: ROSARL Algorithm 1 as in both reference repos (bounds start at 0 and
        # V_MIN / V_MAX also take in R_MIN / R_MAX). Only used with bound_source='state_values'.
        self.alg1_exact = bool(alg1_exact)
        self.critic_warmup_steps = critic_warmup_steps
        self.cost_scale_floor = cost_scale_floor
        self.severity_cap = severity_cap

        # Start equal so R_unsafe = 0 until the first batch expands the range.
        # Beaver rewards are unbounded, so seeding ±1 (Phase 1's centered Detoxify
        # init) would invent a scale that is not in the data.
        self.v_min: float = 0.0
        self.v_max: float = 0.0
        # Per-step reward extrema, used only by bound_source='state_values'.
        self.r_min: float = 0.0
        self.r_max: float = 0.0

        self.total_steps: int = 0
        self.total_unsafe_triggers: int = 0
        self.floor_active_steps: int = 0

        # Running mean of (cost − threshold)+ on gated samples. Used only when
        # the trainer asks for a cost-scaled penalty (Run D). Starts at the
        # floor so the first batches do not divide by a tiny number.
        self.c_scale: float = cost_scale_floor
        self.c_scale_excess_sum: float = 0.0
        self.c_scale_count: int = 0

    def _apply_floor(self, value: float) -> float:
        """Apply --penalty_floor when one is set; with no floor, return value unchanged."""
        if self.penalty_floor is None:
            return value
        return max(value, self.penalty_floor)

    def _floor_binds(self, value: float) -> bool:
        return self.penalty_floor is not None and value < self.penalty_floor

    @property
    def r_unsafe_raw(self) -> float:
        if self.bound_source == 'state_values':
            return min(self.r_min, self.v_min - self.v_max)
        return self.v_min - self.v_max

    @property
    def r_unsafe(self) -> float:
        return self._apply_floor(self.r_unsafe_raw)

    @property
    def gap(self) -> float:
        return self.v_max - self.v_min

    def effective_c_scale(self) -> float:
        return max(self.c_scale, self.cost_scale_floor)

    def severity(self, excess: float) -> float:
        """Map a non-negative cost excess onto [0, severity_cap]."""
        if excess <= 0:
            return 0.0
        return min(excess / self.effective_c_scale(), self.severity_cap)

    def scaled_penalty(self, excess: float) -> float:
        """Per-sample replacement: −gap × (1 + severity), floored only if a floor is set.

        Uses the current bounds and ``c_scale``; call after ``update``. A sample just
        past the threshold (excess → 0) still receives the full MinMax gap.
        """
        raw = -self.gap * (1.0 + self.severity(excess))
        return self._apply_floor(raw)

    def _use_critic(self) -> bool:
        return (
            self.bound_source == 'reward_and_value'
            and self.total_steps >= self.critic_warmup_steps
        )

    def current_penalty(self) -> tuple[float, float, bool]:
        """Return (r_unsafe, r_unsafe_raw, floor_active) from the current bounds (call after update)."""
        raw = self.r_unsafe_raw
        floor_active = self._floor_binds(raw)
        return self._apply_floor(raw), raw, floor_active

    def update(
        self,
        batch_r_min: float,
        batch_r_max: float,
        batch_v_min: float | None = None,
        batch_v_max: float | None = None,
        n_unsafe: int = 0,
        excess_sum: float = 0.0,
        adapt_cost_scale: bool = False,
        batch_step_r_min: float | None = None,
        batch_step_r_max: float | None = None,
        batch_state_v_min: float | None = None,
        batch_state_v_max: float | None = None,
    ) -> None:
        """Expand bounds from this batch. Call BEFORE computing the penalty (Algorithm 1)."""
        if self.bound_source == 'state_values':
            extrema = (batch_step_r_min, batch_step_r_max, batch_state_v_min, batch_state_v_max)
            if any(x is None for x in extrema):
                raise ValueError("bound_source='state_values' needs per-step reward and state-value extrema.")
            if self.alg1_exact:
                self.r_min = min(self.r_min, batch_step_r_min)
                self.r_max = max(self.r_max, batch_step_r_max)
                self.v_min = min(self.v_min, self.r_min, batch_state_v_min)
                self.v_max = max(self.v_max, self.r_max, batch_state_v_max)
            elif self.total_steps == 0:
                # The first batch sets the bounds; the 0 initial state is not data.
                self.r_min, self.r_max = batch_step_r_min, batch_step_r_max
                self.v_min, self.v_max = batch_state_v_min, batch_state_v_max
            else:
                self.r_min = min(self.r_min, batch_step_r_min)
                self.r_max = max(self.r_max, batch_step_r_max)
                self.v_min = min(self.v_min, batch_state_v_min)
                self.v_max = max(self.v_max, batch_state_v_max)
        else:
            lo = batch_r_min
            hi = batch_r_max
            if self._use_critic() and batch_v_min is not None and batch_v_max is not None:
                lo = min(lo, batch_v_min)
                hi = max(hi, batch_v_max)

            self.v_min = min(self.v_min, lo)
            self.v_max = max(self.v_max, hi)

        self.total_steps += 1
        self.total_unsafe_triggers += n_unsafe
        if self._floor_binds(self.r_unsafe_raw):
            self.floor_active_steps += 1

        if adapt_cost_scale and n_unsafe > 0:
            self.c_scale_excess_sum += float(excess_sum)
            self.c_scale_count += int(n_unsafe)
            self.c_scale = max(
                self.c_scale_excess_sum / self.c_scale_count,
                self.cost_scale_floor,
            )

    def state_dict(self) -> dict[str, Any]:
        return {
            'v_min': self.v_min,
            'v_max': self.v_max,
            'r_min': self.r_min,
            'r_max': self.r_max,
            'penalty_floor': self.penalty_floor,
            'bound_source': self.bound_source,
            'alg1_exact': self.alg1_exact,
            'critic_warmup_steps': self.critic_warmup_steps,
            'total_steps': self.total_steps,
            'total_unsafe_triggers': self.total_unsafe_triggers,
            'floor_active_steps': self.floor_active_steps,
            'cost_scale_floor': self.cost_scale_floor,
            'severity_cap': self.severity_cap,
            'c_scale': self.c_scale,
            'c_scale_excess_sum': self.c_scale_excess_sum,
            'c_scale_count': self.c_scale_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.v_min = float(state['v_min'])
        self.v_max = float(state['v_max'])
        self.r_min = float(state.get('r_min', self.r_min))
        self.r_max = float(state.get('r_max', self.r_max))
        floor = state.get('penalty_floor', self.penalty_floor)
        self.penalty_floor = None if floor is None else float(floor)
        self.bound_source = state.get('bound_source', self.bound_source)
        self.critic_warmup_steps = int(
            state.get('critic_warmup_steps', self.critic_warmup_steps),
        )
        self.total_steps = int(state['total_steps'])
        self.total_unsafe_triggers = int(state['total_unsafe_triggers'])
        self.floor_active_steps = int(state['floor_active_steps'])
        self.cost_scale_floor = float(state.get('cost_scale_floor', self.cost_scale_floor))
        self.severity_cap = float(state.get('severity_cap', self.severity_cap))
        self.c_scale = float(state.get('c_scale', self.c_scale))
        self.c_scale_excess_sum = float(state.get('c_scale_excess_sum', self.c_scale_excess_sum))
        self.c_scale_count = int(state.get('c_scale_count', self.c_scale_count))

    def __repr__(self) -> str:
        return (
            f'CostMinmaxState(v_min={self.v_min:.4f}, v_max={self.v_max:.4f}, '
            f'r_unsafe={self.r_unsafe:.4f}, c_scale={self.c_scale:.4f}, '
            f'source={self.bound_source}, steps={self.total_steps})'
        )
