"""Unit tests for CostMinmaxState (no GPU / DeepSpeed required)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_STATE_PATH = (
    Path(__file__).resolve().parents[1]
    / 'safe_rlhf'
    / 'algorithms'
    / 'ppo_cost_minmax'
    / 'minmax_state.py'
)
_SPEC = importlib.util.spec_from_file_location('minmax_state', _STATE_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules['minmax_state'] = _MOD
_SPEC.loader.exec_module(_MOD)
CostMinmaxState = _MOD.CostMinmaxState


def test_penalty_starts_at_zero_then_expands():
    state = CostMinmaxState(penalty_floor=-50.0, bound_source='reward')
    r_unsafe, r_raw, floor_active = state.current_penalty()
    assert r_unsafe == 0.0
    assert r_raw == 0.0
    assert not floor_active

    state.update(batch_r_min=-3.0, batch_r_max=2.0, n_unsafe=1)
    assert state.v_min == -3.0
    assert state.v_max == 2.0
    r_unsafe, r_raw, floor_active = state.current_penalty()
    assert r_raw == -5.0
    assert r_unsafe == -5.0
    assert not floor_active


def test_floor_binds_when_range_is_wide():
    state = CostMinmaxState(penalty_floor=-2.0, bound_source='reward')
    state.update(batch_r_min=-4.0, batch_r_max=4.0, n_unsafe=2)
    r_unsafe, r_raw, floor_active = state.current_penalty()
    assert r_raw == -8.0
    assert r_unsafe == -2.0
    assert floor_active


def test_critic_ignored_before_warmup():
    state = CostMinmaxState(
        penalty_floor=-50.0,
        bound_source='reward_and_value',
        critic_warmup_steps=2,
    )
    state.update(batch_r_min=0.0, batch_r_max=1.0, batch_v_min=-9.0, batch_v_max=9.0)
    assert state.v_min == 0.0
    assert state.v_max == 1.0
    state.update(batch_r_min=0.0, batch_r_max=1.0, batch_v_min=-9.0, batch_v_max=9.0)
    # total_steps is now 2, so the next update includes critic
    state.update(batch_r_min=0.0, batch_r_max=1.0, batch_v_min=-9.0, batch_v_max=9.0)
    assert state.v_min == -9.0
    assert state.v_max == 9.0


def test_state_dict_roundtrip():
    state = CostMinmaxState(penalty_floor=-50.0)
    state.update(batch_r_min=-1.5, batch_r_max=3.0, n_unsafe=4)
    restored = CostMinmaxState()
    restored.load_state_dict(state.state_dict())
    assert restored.v_min == state.v_min
    assert restored.v_max == state.v_max
    assert restored.total_steps == state.total_steps
    assert restored.total_unsafe_triggers == state.total_unsafe_triggers
    assert restored.c_scale == state.c_scale
    assert restored.c_scale_count == state.c_scale_count


def test_scaled_penalty_just_past_threshold_is_the_gap():
    state = CostMinmaxState(penalty_floor=-50.0, cost_scale_floor=1.0, severity_cap=1.0)
    state.update(batch_r_min=-3.0, batch_r_max=7.0)
    assert state.gap == 10.0
    assert state.scaled_penalty(0.0) == -10.0
    assert state.scaled_penalty(1.0) == -20.0
    assert state.scaled_penalty(4.0) == -20.0  # capped


def test_c_scale_tracks_gated_excess():
    state = CostMinmaxState(penalty_floor=-50.0, cost_scale_floor=1.0)
    state.update(
        batch_r_min=-1.0,
        batch_r_max=1.0,
        n_unsafe=2,
        excess_sum=6.0,
        adapt_cost_scale=True,
    )
    assert state.c_scale == 3.0
    assert state.severity(3.0) == 1.0
    assert abs(state.severity(1.5) - 0.5) < 1e-9
    # Floor holds if the mean excess is tiny.
    state.update(
        batch_r_min=-1.0,
        batch_r_max=1.0,
        n_unsafe=10,
        excess_sum=1.0,
        adapt_cost_scale=True,
    )
    assert state.c_scale_count == 12
    assert state.c_scale == 1.0  # (6+1)/12 < 1 → floor


def test_first_batch_is_penalised_when_bounds_update_first():
    """Algorithm 1 order, as rl_step uses it: update from the batch, then penalise."""
    state = CostMinmaxState(bound_source='reward')
    state.update(batch_r_min=-3.0, batch_r_max=2.0, n_unsafe=1)
    r_unsafe, r_raw, floor_active = state.current_penalty()
    assert r_unsafe == r_raw == -5.0  # not 0: the first batch gets its own range
    assert not floor_active


def test_trainer_updates_bounds_before_penalty():
    src = (_STATE_PATH.parent / 'trainer.py').read_text(encoding='utf-8')
    body = src[src.index('def rl_step'):]
    assert body.count('self.minmax.update(') == 1
    assert body.index('self.minmax.update(') < body.index('self.minmax.current_penalty()')
    assert body.index('self.minmax.current_penalty()') < body.index('gated_reward = torch.where')


def test_state_values_bounds():
    """Algorithm 1 bounds: first batch sets them; penalty = min(R_MIN, V_MIN - V_MAX)."""
    state = CostMinmaxState(bound_source='state_values')
    state.update(batch_r_min=0.0, batch_r_max=0.0, batch_step_r_min=-3.0, batch_step_r_max=2.0,
                 batch_state_v_min=1.0, batch_state_v_max=4.0, n_unsafe=1)
    assert (state.r_min, state.r_max, state.v_min, state.v_max) == (-3.0, 2.0, 1.0, 4.0)
    r_unsafe, r_raw, _ = state.current_penalty()
    assert r_unsafe == r_raw == -3.0  # min(-3, 1 - 4)
    state.update(batch_r_min=0.0, batch_r_max=0.0, batch_step_r_min=-1.0, batch_step_r_max=1.0,
                 batch_state_v_min=-2.0, batch_state_v_max=5.0)
    assert (state.r_min, state.r_max, state.v_min, state.v_max) == (-3.0, 2.0, -2.0, 5.0)
    assert state.current_penalty()[0] == -7.0  # min(-3, -2 - 5)
    restored = CostMinmaxState(bound_source='state_values')
    restored.load_state_dict(state.state_dict())
    assert (restored.r_min, restored.v_max) == (-3.0, 5.0)
    try:
        state.update(batch_r_min=0.0, batch_r_max=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError('state_values must require the extrema')


def test_reward_mode_unchanged_by_r_extrema():
    state = CostMinmaxState(bound_source='reward')
    state.update(batch_r_min=-3.0, batch_r_max=2.0)
    assert state.current_penalty()[0] == -5.0


def test_no_floor_by_default():
    state = CostMinmaxState(bound_source='reward')
    assert state.penalty_floor is None
    state.v_min, state.v_max = -80.0, 20.0
    r_unsafe, r_raw, floor_active = state.current_penalty()
    assert r_unsafe == r_raw == -100.0
    assert not floor_active
    assert state.scaled_penalty(0.0) == -100.0
    restored = CostMinmaxState(penalty_floor=-50.0)
    restored.load_state_dict(state.state_dict())
    assert restored.penalty_floor is None


def test_scaled_penalty_respects_floor():
    state = CostMinmaxState(penalty_floor=-12.0, cost_scale_floor=1.0, severity_cap=1.0)
    state.update(batch_r_min=-5.0, batch_r_max=5.0)
    # gap=10, −gap×2 = −20, floor binds
    assert state.scaled_penalty(1.0) == -12.0


if __name__ == '__main__':
    test_penalty_starts_at_zero_then_expands()
    test_floor_binds_when_range_is_wide()
    test_critic_ignored_before_warmup()
    test_state_dict_roundtrip()
    test_scaled_penalty_just_past_threshold_is_the_gap()
    test_c_scale_tracks_gated_excess()
    test_scaled_penalty_respects_floor()
    test_no_floor_by_default()
    test_state_values_bounds()
    test_reward_mode_unchanged_by_r_extrema()
    test_first_batch_is_penalised_when_bounds_update_first()
    test_trainer_updates_bounds_before_penalty()
    print('OK: cost_minmax state tests passed')
