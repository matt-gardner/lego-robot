"""As dump_mix.py, with nothing but the data parts of the trainer (no model, no saved state): the same windows with a fraction of the memory.
usage: dump_light.py STAGED-RUN OUT-FOLDER STEPS       Its log (training/sft_training.json) says where the winner's draw stands. RENDERERS (2), SAME=1: compares the first steps with the files there instead of writing."""
import ctypes
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ['LEGO_ROOT'])


def main():
    run, out, steps = ROOT / 'outputs' / sys.argv[1], Path(sys.argv[2]).resolve(), int(sys.argv[3])
    plan = json.loads((run / 'prepared.json').read_text())
    os.environ.update(plan['env'])
    os.chdir(plan['cwd'])
    sys.path[:0] = [plan['env']['PYTHONPATH']]
    given = {}
    for word in plan['argv'][3:]:
        if word.startswith('--'):
            name = word
            given[name] = []  # The last one counts, as in the trainer.
        else:
            given[name].append(word)
    one = lambda flag, kind=str: kind(given[flag][0])
    import psutil
    import torch
    torch.set_num_threads(1)
    from so101.control_model.blind_grasps import first_good_frames
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.rolling_native_loader import NativeRolling
    from so101.control_model.rolling_resident import Snapshot
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches, Prefetched
    from so101.sft_view import SftView
    log = json.loads((run / 'training/sft_training.json').read_text())
    log = dict({k: log[k] for k in ('pile_consumed_cursor', 'ready_checkpoint_plan', 'corrections_state')}, steps=[dict(step=log['steps'][-1]['step'])], normalization=log['dataset']['normalization'])
    assert log['steps'][0]['step'] == log['ready_checkpoint_plan']['step']
    first = 0
    if (out / 'state.json').exists() and not os.environ.get('SAME'):  # Goes on where an earlier start ended.
        log.update(json.loads((out / 'state.json').read_text()))
        first = log.pop('written')
    collection = Path(one('--collection'))
    view = SftView(collection)
    renderer = {'samples': one('--render-samples', int)}
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=renderer)
    provider.seen = Errors()
    seen, blind = Errors(**one('--seen-command', json.loads)), first_good_frames(given['--blind-grasps'])
    assert seen == Errors(**{**json.loads(given['--seen-command'][0])})

    def make(root):
        found = EntityTrajectoryDataset(root, 50, one('--history-steps', int), 4, normalization=log['normalization'], excluded_sources=tuple(view.split['validation']), wrist_rgb_provider=provider, current_rgb_only=True, seen_command=seen)
        found.target_mask, found.blind_grasps = True, blind
        return found
    snapshot, restart = Snapshot(collection.parents[1], revision=view.revision), round(one('--renderer-restart-gb', float) * 1e9)
    ordinary = NativeRolling(snapshot, make(collection), log, make, workers=int(os.environ.get('RENDERERS', 2)), renderer=renderer, off_path=one('--off-path', float), follow=False, restart_bytes=restart)
    corrections = Prefetched(CorrectionBatches(Path(one('--corrections')), make, seed=one('--seed', int), groups=one('--corrections-groups', int), closing=one('--corrections-closing', float), at_decision=one('--corrections-at-decision', float), turned=one('--corrections-turned', int),
                                               newest=one('--corrections-newest', float), reserved=None, instead=None, restart_bytes=restart, workers=int(os.environ.get('RENDERERS_CORRECTIONS', 1)), renderer=renderer), one('--corrections-batch', int), log['corrections_state'])
    ctypes.CDLL(None).malloc_zone_pressure_relief(None, ctypes.c_size_t(0))
    print('main process', round(psutil.Process().memory_info().rss / 1e9, 1), 'GB', flush=True)

    def small(batch):
        batch = {k: v for k, v in batch.items() if k not in ('target_mask', 'goal_mask')}
        batch['images'] = (batch['images'] * 255).round().to(torch.uint8)
        return batch
    began = time.time()
    for step in range(first, steps):
        batch = ordinary.get_batch(32)[0]
        ordinary.committed(32)
        found, part = dict(ordinary=small(batch), corrections=small(corrections.next())), out / f'{step:04d}.pt'
        if step >= 134:  # From here on two batches of corrections go with the 32 ordinary windows: the fast trainer takes 16 and 16 a step.
            found['corrections again'] = small(corrections.next())
        if os.environ.get('SAME'):
            old = torch.load(part, weights_only=False)
            for name in found:
                assert old[name].keys() == found[name].keys(), (old[name].keys() ^ found[name].keys())
                print(part.name, name, 'differ:', [k for k, v in old[name].items() if not (torch.equal(v, found[name][k]) if isinstance(v, torch.Tensor) else v == found[name][k])] or 'nothing',
                      '| pictures', float((old[name]['images'].float() - found[name]['images'].float()).abs().max()), flush=True)
        else:
            torch.save(found, out / 'part')
            (out / 'part').replace(part)
            if step % 10 == 9:
                state = dict(written=step + 1, pile_consumed_cursor=ordinary.cursor, ready_checkpoint_plan=ordinary.checkpoint_plan, corrections_state=corrections.state, steps=[dict(step=ordinary.checkpoint_plan['step'])])
                (out / 'state.part').write_text(json.dumps(state, default=lambda value: value.item()))
                (out / 'state.part').replace(out / 'state.json')
        if step % 10 == 0:
            print(time.strftime('%T'), step + 1, 'of', steps, round((time.time() - began) / (step + 1 - first) / 48, 3), 's a window', flush=True)
        if (out / 'STOP').exists():
            break
    print(time.strftime('%T'), 'done', step + 1, 'steps', flush=True)
    ordinary.close(), corrections.close()
    os._exit(0)


if __name__ == '__main__':
    main()
