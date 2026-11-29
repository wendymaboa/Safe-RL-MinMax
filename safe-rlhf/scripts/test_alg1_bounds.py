"""--alg1_exact bounds: V bounds take in R bounds and start at 0 (ROSARL Algorithm 1)."""
from safe_rlhf.algorithms.ppo_cost_minmax.minmax_state import CostMinmaxState as S

kw = dict(batch_r_min=0, batch_r_max=0)
old = S(bound_source='state_values')
new = S(bound_source='state_values', alg1_exact=True)
# step-0 numbers from the Blackwell C2 run: r in [-6.906, 3.547], V in [-3.859, 2.719]
for s in (old, new):
    s.update(**kw, batch_step_r_min=-6.906, batch_step_r_max=3.547, batch_state_v_min=-3.859, batch_state_v_max=2.719)
print('old', old.v_min, old.v_max, old.current_penalty()[1])
print('new', new.v_min, new.v_max, new.current_penalty()[1])
assert abs(old.current_penalty()[1] + 6.906) < 1e-9
assert abs(new.current_penalty()[1] + (6.906 + 3.547)) < 1e-9
a = S(bound_source='state_values', alg1_exact=True)
a.update(**kw, batch_step_r_min=1, batch_step_r_max=2, batch_state_v_min=0.5, batch_state_v_max=3)
assert a.r_min == 0 and a.v_min == 0 and a.v_max == 3, (a.r_min, a.v_min, a.v_max)
assert new.state_dict()['alg1_exact'] is True
print('alg1 bounds test OK')
