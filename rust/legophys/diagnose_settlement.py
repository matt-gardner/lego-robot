"""Read captured poses: distinguish sampled travel from a growing motion envelope."""
import argparse
import json
from pathlib import Path

import numpy as np


def angular(a, b):
    chord = np.minimum(np.linalg.norm(a-b, axis=-1), np.linalg.norm(a+b, axis=-1))
    return 4*np.arcsin(np.minimum(chord/2, 1))


def diagnose(capture, report):
    data = np.load(capture)
    ticks = data['tick']
    results = {}
    for key, start, end in [('early_hold', 2700, 4500), ('late_hold', 7700, 12700)]:
        select = (ticks >= start) & (ticks <= end)
        pose = data['xyz_m_wxyz'][select]
        state = data['com_mm_velocity_mm_s_energy_j'][select]
        assert len(pose) == end-start+1
        dt = report['dt']
        radii = np.array([b['radius_m'] for b in report[key]['bodies']])
        translation_range = np.ptp(pose[:, :, :3], axis=0)
        translation_bound = np.linalg.norm(translation_range, axis=1)
        q = pose[:, :, 3:].copy()
        q *= np.where(np.sum(q*q[0], axis=-1, keepdims=True) < 0, -1, 1)
        # Bounding box of sign-aligned unit quaternions bounds any pair's
        # Euclidean chord. The shortest relative rotation is at most pi.
        angular_bound = np.minimum(np.pi, 4*np.arcsin(np.minimum(np.linalg.norm(np.ptp(q, axis=0), axis=1)/2, 1)))
        envelope = translation_bound + radii*angular_bound
        reference = np.linalg.norm(pose[:, :, :3]-pose[0, :, :3], axis=2) + radii*angular(q, q[0])
        path = np.linalg.norm(np.diff(pose[:, :, :3], axis=0), axis=2).sum(axis=0) + radii*angular(q[1:], q[:-1]).sum(axis=0)
        result = dict(start_tick=start, end_tick=end, max_envelope_m=float(envelope.max()),
                      worst_envelope_body=int(envelope.argmax()+1),
                      max_reference_excursion_m=float(reference.max()),
                      max_path_m=float(path.max()), worst_path_body=int(path.argmax()+1),
                      envelope_pass=bool(envelope.max() <= .0001), path_pass=bool(path.max() <= .0001))
        worst = int(path.argmax())
        delta = np.diff(state[:, worst, :3], axis=0)  # COM mm.
        physical = state[1:, worst, 3:6] * dt
        correction = delta-physical
        def signed_motion(x):
            positive = np.maximum(x, 0).sum(axis=0)
            negative = np.minimum(x, 0).sum(axis=0)
            return dict(positive_mm=positive.tolist(), negative_mm=negative.tolist(),
                        net_mm=x.sum(axis=0).tolist(), path_mm=float(np.linalg.norm(x, axis=1).sum()),
                        direction_reversals=np.sum(x[1:]*x[:-1] < 0, axis=0).tolist())
        result['worst_path_diagnosis'] = dict(
            body=worst+1, translation_range_m=translation_range[worst].tolist(),
            translation_diameter_bound_m=float(translation_bound[worst]),
            angular_diameter_bound_rad=float(angular_bound[worst]),
            origin_start_m=pose[0, worst, :3].tolist(), origin_end_m=pose[-1, worst, :3].tolist(),
            origin_net_m=(pose[-1, worst, :3]-pose[0, worst, :3]).tolist(),
            peak_com_speed_mm_s=float(np.linalg.norm(state[:, worst, 3:6], axis=1).max()),
            measured_com_motion=signed_motion(delta), integrated_physical_velocity=signed_motion(physical),
            inferred_geometric_correction=signed_motion(correction),
            reference_prefix_max_m=[float(np.linalg.norm(pose[:k, worst, :3]-pose[0, worst, :3], axis=1).max())
                                    for k in sorted(set([len(pose)//4, len(pose)//2, len(pose)]))])
        results[key] = result
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('capture', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = diagnose(args.capture, json.loads(args.report.read_text()))
    text = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text)
