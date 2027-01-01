"""Ordinary error in degrees and the separation of targets for the averaged weights beside its three members. CPU. usage: avg_look.py"""
import os
from pathlib import Path
import json
import pickle
import sys

sys.path[:0] = ['/Users/matt/lego-robot-turned/src']
import numpy as np

from so101.off_path import robot_geometry
from so101.same_state import AHEAD, compare
from so101.trajectory_data import decode_joints

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
panel = pickle.loads((W / 'turned/panel.pkl').read_bytes())
robot, L = panel.robots[0], np.asarray(panel.limits[0])
info = json.loads((W / 'score/states.json').read_text())
commands = np.array([w['command'] for w in json.loads((W / 'score/windows.json').read_text())])
hand = lambda chunks: np.array([[robot.hand(np.clip(decode_joints(np.asarray(c[r - 1], float), L), L[:, 0], L[:, 1])) for r in AHEAD] for c in chunks])
degrees = lambda c: np.degrees(decode_joints(np.asarray(c, float).reshape(-1, 6), L)).reshape(*np.shape(c))[..., :5]
for name in ('r2s670', 'r2s750', 'r2s1000', 'average'):
    if not (W / f'score1/{name}.npz').exists():
        continue
    z = np.load(W / f'score1/{name}.npz')
    miss = np.abs(degrees(z['windows_plans'][0]) - degrees(z['windows_wanted'])).mean((1, 2))
    r = compare(info['states'], hand(z['states_plans'][0]), hand(z['states_wanted']), piles=info['piles'])
    print(f"{name:8} ordinary error {miss.mean():.2f} degrees", {c: round(float(miss[commands == c].mean()), 2) for c in sorted(set(commands))}, '| loss', round(float(z['windows_loss'].mean()), 4), '| separation', r['separation'], 'error mm', r['error_mm'], 'own target nearest', round(r['own_target_nearest'], 2))
