"""Bounded same-build cached-vs-cold contact audit; never restores a foreign build."""
import argparse
import hashlib
import json
from pathlib import Path

from legophys import World
import legophys._native as native


def audit(snapshot, expected_native_sha256, steps, output):
    actual = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    if actual != expected_native_sha256:
        raise ValueError(f'native build mismatch: {actual}; refusing snapshot restore')
    world = World.restore(snapshot.read_bytes())
    rows = []
    peak = None
    for k in range(steps + 1):
        cached = world.contacts()
        cold = world.current_contacts()
        rows.append(dict(tick=world.tick, step_peak_m=peak,
                         cached_worst=min(cached, key=lambda x:x[2]) if cached else None,
                         cold_worst=min(cold, key=lambda x:x[2]) if cold else None,
                         body1_pose=world.poses()[0], body1_velocity=world.velocities()[0],
                         cached_static_body1=[c for c in cached if c[:2] == (0, 1)],
                         cold_static_body1=[c for c in cold if c[:2] == (0, 1)]))
        if k < steps:
            peak = world.step(1)
    result = dict(native_sha256=actual, snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                  steps=steps, rows=rows,
                  scope='same-build post-restore continuation; does not reconstruct preceding tick or test new oracle')
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('expected_native_sha256')
    parser.add_argument('--steps', type=int, default=5, choices=range(0, 21))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.snapshot, args.expected_native_sha256, args.steps, args.output)
