"""Exercise typed self-link ledger rows using the real MJCF collision fixtures.

All worlds are constructed fresh, never from a saved or foreign-build snapshot.
Compare public physical/contact state, not post-step snapshot bytes: compiled arm
snapshots also serialize wall-clock profiling durations. MuJoCo dynamics is
forbidden; it is used only for compilation and kinematic fixture placement.
"""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys.mjcf_scene import load

import check_mjcf
from check_api import state
from arm_impulse_balance import frozen_arm_balance


def check(trace, output):
    examples = []
    intervals = []
    balances = []

    class PairedWorld:
        def __init__(self, off, on):
            self.off, self.on = off, on

        def __getattr__(self, name):
            return getattr(self.on, name)

        def step(self, count):
            frames, dq = self.on.arm_poses(), self.on.joint_velocities()
            off_peak, on_peak = self.off.step(count), self.on.step(count)
            assert off_peak == on_peak
            assert state(self.off) == state(self.on)
            for body in range(len(self.on.poses()) + 1):
                assert self.off.support_impulses(body) == self.on.support_impulses(body)
            ledger = self.on.impulse_ledger()['last_native_interval']
            assert ledger['body_velocity_impulses_complete']
            assert ledger['arm_rows_registered'] == ledger['arm_rows_final_recorded']
            assert ledger['arm_final_pass_observed'] and not ledger['dropped_records']
            assert not ledger['full_arm_momentum_complete']
            assert not ledger['static_reaction_impulses_complete']
            assert count == 1  # Frozen operator is for this ONE native interval.
            balance = frozen_arm_balance(frames, dq, self.on.joint_velocities(), ledger)
            assert balance['frozen_operator_residual_norm_nms'] < 1e-12
            balances.append(balance)
            rows = [r for r in ledger['pairs'] if r['producer'] == 'arm_self_native_solver']
            for row in rows:
                assert row['a']['kind'] == row['b']['kind'] == 'arm'
                assert row['a']['body_id'] is None and row['b']['body_id'] is None
                assert {row['a']['link_id'], row['b']['link_id']} == {0, 4}
                assert row['a']['link_id'] != row['b']['link_id']
            examples.extend(rows)
            intervals.append(dict(pre_tick=ledger['pre_tick'], post_tick=ledger['post_tick'],
                                  self_rows=len(rows)))
            return on_peak

    def paired_load(*args, **kwargs):
        off, *mapping = load(*args, **kwargs)
        on, *other = load(*args, **kwargs)
        assert mapping[0] == other[0] and mapping[2] == other[2]
        np.testing.assert_array_equal(mapping[1], other[1])
        assert off.save() == on.save()
        on.configure_impulse_ledger()
        return PairedWorld(off, on), *mapping

    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        with patch.object(check_mjcf, 'load', paired_load):
            check_mjcf.check(trace.resolve())
    assert examples, 'fixture failed to exercise any real self-contact solver rows'
    result = dict(native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                  fresh_worlds_only=True, exact_observer_on_off_physical_contact_state=True,
                  foreign_snapshot_input=False, mj_step_forbidden=True,
                  self_link_zero_not_static_body_zero=True,
                  self_rows=len(examples), intervals=intervals, example=examples[0],
                  frozen_operator_arm_balances=balances)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({**{k: v for k, v in result.items() if k not in ('example', 'frozen_operator_arm_balances')},
                      'maximum_frozen_operator_arm_residual_nms': max(v['frozen_operator_residual_norm_nms'] for v in balances)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trace', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.trace, args.output)
