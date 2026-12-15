"""NaN hunter around the data worker's generator (unchanged inputs/CLI). Steps
the generator's Recorder one tick at a time, keeps the world bytes from up to
200 ticks earlier, and on the first non-finite pose/velocity or engine panic
writes that pre-failure snapshot plus the failing tick to OUT.
usage: nan_hunt.py OUT -- <generator CLI args>"""
import importlib.util, json, math, sys
from pathlib import Path
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
gen = '/mnt/dockyard/lego-robot-data/outputs/pile-generator-001/build_large_catalog_piles.py'
spec = importlib.util.spec_from_file_location('gen', gen); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
state = {'saved': None, 'saved_tick': None, 'ring': []}
def run(self, ticks, settle_check=False):
    done = 0
    while done < ticks:
        if self.w.tick % 50 == 0:
            state['ring'].append((self.w.tick, bytes(self.w.save())))
            state['ring'] = state['ring'][-4:]
        try:
            self.w.step(1)
        except BaseException as e:
            t, data = state['ring'][0]
            (out / f'pre_{t}.snapshot').write_bytes(data)
            (out / 'FAIL.json').write_text(json.dumps(dict(tick=self.w.tick, error=repr(e), snapshot_tick=t, bodies=len(self.w.poses()))))
            raise
        done += 1
        bad = [i for i, (p, v) in enumerate(zip(self.w.poses(), self.w.velocities())) if not all(map(math.isfinite, list(p) + list(v)))]
        if bad:
            t, data = state['ring'][0]
            (out / f'pre_{t}.snapshot').write_bytes(data)
            (out / 'FAIL.json').write_text(json.dumps(dict(tick=self.w.tick, nonfinite_bodies=bad, snapshot_tick=t)))
            raise SystemExit('nonfinite at tick %d bodies %s' % (self.w.tick, bad))
        if done % self.every == 0:
            self.snap()
        if settle_check and self.w.time > 1.5 and self.w.settlement(criterion="path")["settled"]:
            return True
    return False
b.Recorder.run = run
sys.argv = [gen] + sys.argv[sys.argv.index('--') + 1:]
b.main()
