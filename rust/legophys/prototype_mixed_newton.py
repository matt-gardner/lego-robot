"""Standalone semismooth Newton prototype for the ORIGINAL projection fixed points.

No engine uses this. Newton globalization is numerical root finding, not physical
friction/damping/compliance. Report dense solves, evaluations and feasibility.
"""
import argparse
import copy
import json
from pathlib import Path
import struct
from unittest.mock import patch

import mujoco as mj
import numpy as np
from legophys.mjcf_scene import load

from check_frozen_grasp import decode, matrix, row_metrics
from prototype_mixed_block import numeric_model


def encode(value):
    if isinstance(value, float):
        return 'f64:'+struct.pack('>d', value).hex()
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    return value


def ball(value, radius, derivative, radius_derivative):
    norm = float(np.linalg.norm(value))
    if norm <= radius:
        return value, derivative
    direction = value/norm
    projected = direction*radius
    jac = (radius/norm)*(np.eye(len(value))-np.outer(direction, direction))@derivative
    return projected, jac+np.outer(direction, radius_derivative)


def fixed_point(p, free_velocity, k, row_indices, rows):
    """Block-Jacobi map with each row's exact normal/friction/torque projection.

Its zeros preserve the existing non-dilatant Signorini/Coulomb fixed points;
angular response includes that row's own linear update, as in native sweep.
"""
    size = len(p)
    eye = np.eye(size)
    projected, derivative = np.zeros(size), np.zeros((size, size))
    c = free_velocity+k@p
    for indices, row in zip(row_indices, rows, strict=True):
        n = indices[0]
        trial_load = p[n]-c[n]/k[n, n]
        load = max(0., trial_load)
        dl = eye[n]-k[n]/k[n, n] if trial_load > 0 else np.zeros(size)
        projected[n], derivative[n] = load, dl
        if len(indices) == 1:
            continue
        linear, tangent, angular = indices[:3], indices[1:3], indices[3:]
        sigma = k[tangent[0], tangent[0]]+k[tangent[1], tangent[1]]
        cross_normal = k[tangent, n]
        trial = p[tangent]-(c[tangent]+cross_normal*(load-p[n]))/sigma
        dt = eye[tangent]-(k[tangent]+np.outer(cross_normal, dl-eye[n]))/sigma
        projected[tangent], derivative[tangent] = ball(trial, load, dt, dl)
        aa = k[np.ix_(angular, angular)]
        al = k[np.ix_(angular, linear)]
        trial = p[angular]-(c[angular]+al@(projected[linear]-p[linear]))/np.trace(aa)
        dt = eye[angular]-(k[angular]+al@(derivative[linear]-eye[linear]))/np.trace(aa)
        twist = angular[0]
        projected[twist] = np.clip(trial[0], -5*load, 5*load)
        derivative[twist] = 5*dl if trial[0] > 5*load else -5*dl if trial[0] < -5*load else dt[0]
        projected[angular[1:]], derivative[angular[1:]] = ball(trial[1:], .5*load, dt[1:], .5*dl)
    return p-projected, eye-derivative


def solve(packet):
    state, rows, body_id, body, u, y, g, p, a, coordinates, bases, row_indices = numeric_model(packet)
    p = p.copy()
    p0 = p.copy()
    free = u-y@p
    k = g@y
    free_c = g@free+a
    scale = np.sqrt(np.diag(k))
    evaluations = dense_solves = backtracks = 0
    history = []
    stop = 'iteration_ceiling'
    for iteration in range(256):
        residual, jac = fixed_point(p, free_c, k, row_indices, rows)
        evaluations += 1
        row_residual = max(float(np.linalg.norm(residual[idx[:3]])) for idx in row_indices)
        row_residual = max(row_residual, max((float(np.linalg.norm(residual[idx[3:]])) for idx in row_indices if len(idx) > 3), default=0.))
        history.append(row_residual)
        if row_residual <= 1e-6:
            stop = 'original_numeric_update_tolerance'
            break
        merit = float(np.linalg.norm(scale*residual))
        scaled_jac = jac*np.outer(scale, 1/scale)
        delta, _, rank, _ = np.linalg.lstsq(scaled_jac, -scale*residual, rcond=None)
        dense_solves += 1
        delta /= scale
        step = 1.
        accepted = False
        for search in range(30):
            proposal = p+step*delta
            trial, _ = fixed_point(proposal, free_c, k, row_indices, rows)
            evaluations += 1
            if np.linalg.norm(scale*trial) <= (1-1e-4*step)*merit:
                p = proposal
                accepted = True
                break
            step *= .5
            backtracks += 1
        if not accepted:
            stop = 'root_line_search_stalled'
            break
    final_residual, _ = fixed_point(p, free_c, k, row_indices, rows)
    evaluations += 1
    final_norm = max(float(np.linalg.norm(final_residual[idx[:3]])) for idx in row_indices)
    final_norm = max(final_norm, max((float(np.linalg.norm(final_residual[idx[3:]])) for idx in row_indices if len(idx) > 3), default=0.))
    candidate_u = free+y@p
    candidate = copy.deepcopy(state)
    candidate['bodies'][body_id]['velocity'] = candidate_u[:3].tolist()
    candidate['bodies'][body_id]['spin'] = candidate_u[3:6].tolist()
    candidate['dq'] = candidate_u[6:].tolist()
    for row in candidate['rows']:
        row['impulse'] = [0., 0., 0.]
        row['torque'] = [0., 0., 0.]
    for value, (i, axis, angular) in zip(p, coordinates, strict=True):
        key = 'torque' if angular else 'impulse'
        candidate['rows'][i][key] = (np.array(candidate['rows'][i][key])+bases[i][axis]*value).tolist()
    cones = []
    dv, dw, dq = np.zeros(3), np.zeros(3), np.zeros(6)
    for old, row in zip(rows, candidate['rows'], strict=True):
        n, impulse, torque = map(np.array, (row['normal'], row['impulse'], row['torque']))
        load = float(n@impulse)
        tangential = impulse-n*load
        axial = float(n@torque)
        cones.append(dict(slot=row['slot'], normal_negative=max(0., -load),
            tangent_excess=max(0., float(np.linalg.norm(tangential))-load) if row['approach_speed'] == 0 else float(np.linalg.norm(tangential)),
            rolling_excess=max(0., float(np.linalg.norm(torque-n*axial))-.5*load),
            twisting_excess=max(0., abs(axial)-5*load)))
        dp, dt = impulse-old['impulse'], torque-old['torque']
        dv += body['inverse_mass']*dp
        dw += matrix(body['inverse_inertia'], 3, 3)@(np.cross(old['arm'], dp)+dt)
        dq -= matrix(old['response']).T@dp+matrix(old['spin_response']).T@dt
    momentum_error = float(np.max(np.abs((candidate_u-u)-np.r_[dv, dw, dq])))
    if dense_solves == 0:
        # A valid existing fixed point is an exact no-op, including cache bits.
        candidate = copy.deepcopy(state)
        candidate_u = u.copy()
    # Directional derivative check away from exact cone seams; diagnostic only.
    rng = np.random.default_rng(1266)
    test = p0+rng.normal(size=len(p))*np.maximum(1., np.abs(p0))*.003
    direction = rng.normal(size=len(p))
    epsilon = 1e-4
    f, derivative = fixed_point(test, free_c, k, row_indices, rows)
    finite = (fixed_point(test+epsilon*direction, free_c, k, row_indices, rows)[0]-fixed_point(test-epsilon*direction, free_c, k, row_indices, rows)[0])/(2*epsilon)
    derivative_error = float(np.linalg.norm(finite-derivative@direction)/max(1., np.linalg.norm(finite)))
    packet_out = copy.deepcopy(packet)
    if dense_solves != 0:
        packet_out['state'] = encode(candidate)
    return dict(stop=stop, residual_history_native=history, dense_solves=dense_solves,
        function_evaluations=evaluations, line_search_backtracks=backtracks,
        original_tolerance=1e-6, nonlinear_ceiling=256, scalar_sweeps_added=0,
        numerical_line_search='Armijo1e-4 with halving, at most30 merit probes; no physical damping/compliance',
        raw_residual_after=final_norm, directional_derivative_relative_error=derivative_error,
        max_component_momentum_response_error=momentum_error, cone_excesses_native=cones,
        before=row_metrics(state), after=row_metrics(candidate), candidate_packet=packet_out,
        already_valid_cache_packet_preserved=packet_out == packet if dense_solves == 0 else None,
        cone_law_changed=False, limitations='Standalone projection-root prototype only. Native first-sweep check and explicit cone/complementarity checks still required; no full-grasp or performance claim.')


def native_check(result, template):
    saved = template.save()
    replay = json.loads(template.replay_frozen_local_constraints(json.dumps(result['candidate_packet'])))
    curve = decode(replay['iterations'])
    assert template.save() == saved
    result['native_original_first_sweep_residual'] = curve[0]
    result['native_original_iterations_until_stop'] = len(curve)
    result['native_original_final_residual'] = curve[-1]
    # The native replay is validation only. Its output never replaces the candidate.


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('packets', type=Path, nargs='+')
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    template = None
    if args.trace:
        trace = json.loads(args.trace.read_text())
        collection = args.trace.parents[2]
        with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
            template, _, _, _ = load(collection/'families'/Path(trace['entry']['root']).name/'model.xml',
                collection.parents[1]/'assets/robot-model/assets', trace['rows'][0]['pre_qpos'])
    results = []
    for path in args.packets:
        result = solve(json.loads(path.read_text()))
        result['input'] = str(path)
        if template is not None:
            native_check(result, template)
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('candidate_packet', 'before', 'after', 'residual_history_native')}))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
