"""The round's real start on the CPU: the staged command itself, with one step, few scored windows and coarse pictures. Finds mistakes in continuing, drawing, stepping, logging and saving. usage: rehearse_round.py STAGED-FOLDER"""
import json
import os
from pathlib import Path
import sys
import threading
import time

SRC = '/Users/matt/lego-robot-turned/src'
sys.path.insert(0, SRC)


def watch():
    import psutil
    swap = psutil.swap_memory().used
    while True:
        if psutil.virtual_memory().available < 35e9 or psutil.swap_memory().used > swap + 3e8:
            print('REHEARSAL STOPPED: memory', psutil.virtual_memory().available / 1e9, flush=True)
            for child in psutil.Process().children(recursive=True):
                child.kill()
            os._exit(9)
        time.sleep(3)


def main():
    import torch
    import types

    torch.set_num_threads(6)
    threading.Thread(target=watch, daemon=True).start()
    prepared = json.loads((Path(sys.argv[1]) / 'prepared.json').read_text())
    os.environ.update(prepared['env'])
    argv = prepared['argv'][prepared['argv'].index('so101.train_entity_sim') + 1:]

    def put(flag, *values):
        while flag in argv:
            at = argv.index(flag)
            end = next((i for i in range(at + 1, len(argv)) if argv[i].startswith('--')), len(argv))
            del argv[at:end]
        argv.extend([flag, *map(str, values)])
    first = int(argv[len(argv) - 1 - argv[::-1].index('--validation-from') + 1])
    put('--device', 'cpu'), put('--stop-at', first + 1), put('--validation-interval', 1), put('--keep-states', first + 1), put('--render-samples', 8)
    put('--render-workers', 1), put('--corrections-workers', 1), put('--micro-batch-size', 8), put('--allow-device-rng-migration'), put('--device-rng-seed', 1)
    source = (Path(SRC) / 'so101/train_entity_sim.py').read_text()
    assert source.count("or device != 'mps'") == 1
    module = types.ModuleType('so101.train_entity_sim')
    module.__file__, module.__package__ = SRC + '/so101/train_entity_sim.py', 'so101'
    import so101
    sys.modules['so101.train_entity_sim'] = so101.train_entity_sim = module
    exec(compile(source.replace("or device != 'mps'", ''), module.__file__, 'exec'), module.__dict__)
    # Few windows are scored: the scores themselves are as they always were.
    import so101.same_state as same
    whole, scoring = same.SameState.__init__, same.SameState.evaluate
    same.SameState.__init__ = lambda self, *a, **k: whole(self, *a, **{**k, 'most': 2})

    def few(self, *a, **k):
        chosen = [i for i, state in enumerate(self.states) if state in sorted(set(self.states))[:1]]
        for key, value in list(vars(self).items()):
            if isinstance(value, list) and len(value) > len(chosen) and key != 'states':
                setattr(self, key, [value[i] for i in chosen])
        self.states = [self.states[i] for i in chosen] if len(self.states) > len(chosen) else self.states
        return scoring(self, *a, **k)
    same.SameState.evaluate = few
    import so101.control_model.dense_validation as dense
    dense.spread = lambda frames, middle: [0 if middle is None else middle]  # One window of each recording.
    sys.argv = ['train', *argv]
    print(time.strftime('%T'), 'begins', argv, flush=True)
    module.main()
    print(time.strftime('%T'), 'REHEARSAL ENDED WELL', flush=True)


if __name__ == '__main__':
    main()
