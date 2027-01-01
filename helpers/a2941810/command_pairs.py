"""Scenes with the same state and piece but different commands, from command-pairs.json: only those right above the piece, none on a barred pile; both states are compared.
-> command-pairs/groups.json (as push-goals-*/groups.json), command-pairs/only.json, push-groups-push-commands.json. CPU."""
import json
import os
from pathlib import Path
import sys

import numpy as np

W, P = Path(__file__).parent, Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.trajectory_data import load_trajectory

barred, groups, left = set(json.loads((W / 'barred-piles.json').read_text())['barred']), {}, []
for pair in json.loads((P / 'results/push-goal/command-pairs.json').read_text()):
    if not pair['right_above']:
        continue
    if pair['pile'] in barred:
        left.append(pair['pile'])
        continue
    recordings, states = {}, []
    for command in ('grasp', 'push'):
        t = load_trajectory(P / pair[command].split('lego-planner-takeover/')[1])
        tick, phase = t.doc['correction']['decision_tick'], np.asarray(t['tick_phase'])
        stroke = np.flatnonzero(phase[tick:] == 'push')
        assert t.command['phrase'].startswith(command) and t.command['target_index'] == pair['target'], (pair, t.command)
        recordings[f"{pair['pile']}/{t.folder.name}"] = dict(command=command, decision_tick=tick, land_tick=int(tick + stroke[0]) if len(stroke) else None)
        states.append(np.concatenate((np.asarray(t['tick_joint_positions_rad'])[tick], np.asarray(t['applied_joint_targets_rad'])[tick - 1])))
    assert np.abs(states[0] - states[1]).max() < 1e-6, pair
    groups[f"{pair['pile']}-{pair['state']}"] = dict(target=pair['target'], recordings=recordings)
out = W / 'command-pairs'
out.mkdir(exist_ok=True)
(out / 'groups.json').write_text(json.dumps(groups, indent=1))
(out / 'only.json').write_text(json.dumps([name.split('/')[-1] for g in groups.values() for name in g['recordings']]))
(W / 'push-groups-push-commands.json').write_text(json.dumps([str(out / 'groups.json')]))
print(len(groups), 'scenes, left out on barred piles', left, '| ticks until the stroke', [r['land_tick'] and r['land_tick'] - r['decision_tick'] for g in groups.values() for r in g['recordings'].values() if r['command'] == 'push'])
