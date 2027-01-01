"""How large and how slow is the engine's saved state? One recording's start, on this machine, no model, no GPU. usage: state_size.py"""
import json
import os
from pathlib import Path
import pickle
import sys
import time
import zlib

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import legophys

P = Path(os.environ['LEGO_PLANNER']) / 'data/trajectories'
rows = [row for row in json.loads((Path(os.environ['LEGO_PLANNER']) / 'other-commands/dagger-1/STARTS.json').read_text())]
from so101 import arm_planner as planner, demo_recorder
from so101.trajectory_data import load_trajectory
from so101.policy_trial import PolicyTrial
data = Path(os.environ['LEGO_ROOT']) / 'data'
print('engine', legophys.__version__)
robots = sorted((data / 'robot').glob('*.xml')) + sorted((data / 'robot').glob('*.urdf'))
arm = planner.Arm(str(robots[0]))
for wanted in (25, 60):
    row = min((r for r in rows if r['command'] == 'grasp' or wanted < 40), key=lambda r: abs(r['pieces'] - wanted))
    trajectory = load_trajectory(P / row['trajectory'])
    began = time.time()
    trial = PolicyTrial(arm, trajectory, None, row['late'], dict(native_sha256=None, settings=None) if False else None)
    world = trial.demo.world
    prepared = time.time() - began
    began = time.time(); state = world.save(); took = time.time() - began
    raw = state if isinstance(state, (bytes, bytearray)) else pickle.dumps(state, protocol=5)
    began = time.time(); small = zlib.compress(raw, 1); packed = time.time() - began
    began = time.time(); world.reset(state); back = time.time() - began
    print(row['pieces'], 'pieces | prepared in', round(prepared, 1), 's | state', type(state).__name__, round(len(raw) / 1e6, 2), 'MB, packed', round(len(small) / 1e6, 2), 'MB | save', round(took * 1e3, 1), 'ms, pack', round(packed * 1e3, 1), 'ms, reset', round(back * 1e3, 1), 'ms', flush=True)
