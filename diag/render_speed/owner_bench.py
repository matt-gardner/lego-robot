"""Render fixed windows through one render owner; save outputs and a timing table.

usage: owner_bench.py DATA OUT.pkl [--piles N] [--per-command N] [--profile]

Windows are the same for every code version, so two OUT files can be compared
with compare_outputs.py.
"""
import argparse
from collections import defaultdict
import cProfile
import pickle
from pathlib import Path
import pstats
import time

from so101.control_model.dense_render_owner import Owner
from so101.sft_view import SftView, current


def fixed_windows(view, piles, per_command):
    """The first `per_command` spread-out windows of each command on the first piles that have most commands."""
    by_pile = defaultdict(lambda: defaultdict(list))
    for key in view.report['train_segments']:
        spec = view.report['segments'][key]
        row = next(r for r in view.report['recordings'].values() if r['trajectory'] == spec['trajectory'])
        by_pile[row['pile_sha256']][row['command']].append((key, spec))
    order = sorted(by_pile, key=lambda p: (-len(by_pile[p]), p))[:piles]
    for pile in order:
        for command in sorted(by_pile[pile]):
            key, spec = by_pile[pile][command][0]
            offsets = spec['offsets']
            for i in range(per_command):
                yield pile, key, offsets[(2 * i + 1) * len(offsets) // (2 * per_command)]


def request(view, pile, key, offset):
    episode, rows = view.segment(key)
    window = rows[offset:offset + 51]
    return dict(source=key, episode={k: episode[k] for k in ('recording_id', 'recording_sha256', 'target', 'task', 'dense_recording', 'frames_sha256')},
                pile_sha256=pile, offset=offset, frames=[r['source_frame'] for r in window], ticks=[r['tick'] for r in window],
                roles=window[0]['command_roles'], reuse_label_window=False, audit_masks=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--piles', type=int, default=3)
    parser.add_argument('--per-command', type=int, default=2)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    root = args.data / 'sft/revisions' / current(args.data / 'sft')
    view = SftView(root)
    requests = [request(view, *w) for w in fixed_windows(view, args.piles, args.per_command)]
    owner, results = Owner(root), []
    profiler = cProfile.Profile() if args.profile else None
    for r in requests:
        began = time.monotonic()
        if profiler:
            profiler.enable()
        out = owner(r)
        if profiler:
            profiler.disable()
        t = out['telemetry']
        print(f"{r['pile_sha256'][:6]} {r['episode']['task']:6} {r['frames'][0]:5} {t['binding']:9} total {time.monotonic() - began:7.3f}"
              f" bind {t['bind_seconds']:7.3f} label {t['rgb_begin'] - t['label_begin']:7.3f} rgb {t['rgb_end'] - t['rgb_begin']:7.3f}", flush=True)
        results.append(dict(key=(r['source'], r['offset']), task=r['episode']['task'], rgb=out['rgb'], labels=out['labels'], telemetry=t))
    owner.close()
    args.out.write_bytes(pickle.dumps(results))
    if profiler:
        pstats.Stats(profiler).sort_stats('cumulative').print_stats(45)


if __name__ == '__main__':
    main()
