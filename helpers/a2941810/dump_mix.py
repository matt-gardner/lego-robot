"""The very windows the winner would train on next, rendered but not trained on: ordinary ones and corrections in the winner's own draw, stored for the fast trainer. CPU only.
usage: dump_mix.py STAGED-RUN OUT-FOLDER STEPS       a step: 32 ordinary windows and 16 corrections. Goes through the real trainer up to its first step, so that everything is told and drawn as there. STOP file in OUT ends it."""
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ['LEGO_ROOT'])


def main():
    run, out, steps = ROOT / 'outputs' / sys.argv[1], Path(sys.argv[2]).resolve(), int(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((run / 'prepared.json').read_text())
    assert Path(plan['env']['PYTHONPATH'].split(':')[0]).parent.name == 'code-closing'
    os.environ.update(plan['env'])
    os.chdir(plan['cwd'])
    sys.path[:0] = [plan['env']['PYTHONPATH']]
    argv = plan['argv'][3:]
    argv[argv.index('--render-workers') + 1] = os.environ.get('RENDERERS', '2')
    at = argv.index('--mps-limit-gb')
    del argv[at:at + 2]
    import torch
    torch.set_num_threads(1)
    from so101 import corrections, train_entity_sim as trainer
    from so101.control_model import rolling_native_admission as admission, rolling_native_loader as loader
    made = {}

    def remember(kind, name):
        first = kind.__init__

        def begin(self, *args, **settings):
            made[name] = self
            return first(self, *args, **settings)
        kind.__init__ = begin
    remember(loader.NativeRolling, 'ordinary')
    remember(corrections.Prefetched, 'corrections')
    usual = admission.require

    def require(fine, why):  # Only the device is another one; every other change is refused as always.
        if not fine and str(why).startswith('non-data configuration changed') and "'device'" in str(why):
            print('admitted:', why, flush=True)
            return
        usual(fine, why)
    admission.require = require

    def small(batch):
        batch = {k: v for k, v in batch.items() if k not in ('target_mask', 'goal_mask')}
        batch['images'] = (batch['images'] * 255).round().to(torch.uint8)
        return batch

    def instead(policy, batch, *rest, **more):
        began = time.time()
        frame, freed = sys._getframe(1), 0  # Nothing is trained here, so the weights and the saved state go: the neighbours on this Mac need the memory.
        while frame is not None:
            for value in list(frame.f_locals.values()):
                if isinstance(value, dict) and {'model', 'optimizer'} <= value.keys():
                    value.clear()
                elif isinstance(value, torch.optim.Optimizer):
                    value.state.clear()
            frame = frame.f_back
        for tensor in [*policy.parameters(), *policy.buffers()]:
            freed += tensor.numel() * tensor.element_size()
            tensor.data = torch.empty(0)
        import gc
        gc.collect()
        import ctypes
        import psutil
        held = psutil.Process().memory_info().rss
        ctypes.CDLL(None).malloc_zone_pressure_relief(None, ctypes.c_size_t(0))  # The Mac keeps freed memory with the process until asked.
        print('memory of this process', round(held / 1e9, 1), '->', round(psutil.Process().memory_info().rss / 1e9, 1), 'GB', flush=True)
        print('freed', round(freed / 1e9, 1), 'GB of weights', flush=True)
        for step in range(steps):
            if step:
                batch = made['ordinary'].get_batch(32)[0]
            made['ordinary'].committed(32)
            extra = made['corrections'].next()
            part = out / f'{step:04d}.pt'
            torch.save(dict(ordinary=small(batch), corrections=small(extra)), out / 'part')
            (out / 'part').replace(part)
            if step == 0:
                print({k: (tuple(v.shape), str(v.dtype)) if isinstance(v, torch.Tensor) else type(v).__name__ for k, v in extra.items()}, flush=True)
            if step % 10 == 0:
                print(time.strftime('%T'), step + 1, 'of', steps, round((time.time() - began) / (step + 1) / 48, 3), 's a window', flush=True)
            if (out / 'STOP').exists():
                break
        print(time.strftime('%T'), 'done', step + 1, 'steps', flush=True)
        for own in made.values():
            own.close()
        os._exit(0)
    trainer.supervised_batch_losses = instead

    class Processor(str):  # 'cpu' for torch, but the trainer's question whether it is on the Mac's GPU is answered yes: it admits nothing else.
        __hash__ = str.__hash__

        def __eq__(self, other):
            return other == 'mps' or str.__eq__(self, other)

        def __ne__(self, other):
            return not self == other
    train = trainer.train

    def on_processor(*args, **settings):
        assert args.count('mps') == 1
        return train(*[Processor('cpu') if value == 'mps' else value for value in args], **settings)
    trainer.train = on_processor
    sys.argv = ['train_entity_sim', *argv]
    trainer.main()


if __name__ == '__main__':
    main()
