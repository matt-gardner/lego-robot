"""try_facts.py OUT.jsonl FILES... : one row for every try of the planner on the pieces in FILES that it finds: step, outcome, seconds, and how long it ran on after the piece was out of the fingers.

lost_s: simulated seconds from the last tick in which a finger touched the piece, after the jaws had closed, to the end of the try.
gap_s: the longest time without touch between closing and the end that was followed by touch again. An early end must wait longer than any gap of a try that works.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from so101 import arm_planner as planner, demo_recorder
from so101.demo_recorder import DT
from so101.play import table as tables
from so101.play.piles import Piles


def main():
    home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
    demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
    table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot)))); out = open(sys.argv[1], 'a')
    real, watch = tables.command_continuation.goings, {}
    tick = demo_recorder.Recorder.tick
    def ticked(self):
        began = time.monotonic(); tick(self); phase = self.phase
        watch.setdefault('s', {}); watch['s'][phase] = watch['s'].get(phase, 0.) + time.monotonic() - began
        if phase in ('lift', 'hold'):
            watch.setdefault('touch', []).append(bool({4, 5} & set(self.touching)))
    demo_recorder.Recorder.tick = ticked
    def shown(command, begin, **state):
        arms = []
        def told():
            trial = begin(); arms.append(trial.demo.arm); return trial
        mark = time.monotonic(); watch.clear()
        for report, going in real(command, told, **state):
            arm, touch = arms[-1], np.array(watch.get('touch', []), bool); last = np.flatnonzero(touch); gap = longest = 0
            for t in touch[:last[-1] + 1] if len(last) else ():
                gap = 0 if t else gap + 1; longest = max(longest, gap)
            row = dict(now, step=getattr(arm.other_grasps, '__name__', 'usual') + (f' {1e3 * arm.shover.touch:.0f}' if arm.shover else ''), good=bool(report['success']), why=report.get('why'), s=round(time.monotonic() - mark, 1), physics={k: round(v, 1) for k, v in watch.get('s', {}).items()},
                       lost_s=None if not len(touch) else round((len(touch) - 1 - (last[-1] if len(last) else -1)) * DT, 2), gap_s=round(longest * DT, 2), ticks=len(touch))
            out.write(json.dumps(row) + '\n'); out.flush(); mark = time.monotonic(); watch.clear()
            yield report, going
    tables.command_continuation.goings = shown
    rows = sorted((r for f in sys.argv[2:] for r in map(json.loads, open(f)) if r['found']), key=lambda r: r['pile']); loaded = None
    for r in rows:
        now = dict(pile=r['pile'], target=r['target'])
        if loaded != r['pile']:
            p = piles.record(r['pile']); table.load(dict(parts=[p['raw'][x] for x in p['parts']], poses=p['poses'], walls=[])); bodies = np.array(table.state()['bodies']); loaded = r['pile']
        table.q, table.jaw_set = np.array(table.home), False; table._fresh(bodies); table.begin('grasp', r['target']); told = dict(done=False)
        while not told['done']: told = table.plan()
        table.running = False


if __name__ == '__main__':
    main()
