"""One coupled sticking-branch calculation; reject infeasible cones, never clip to pass."""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from check_frozen_grasp import cross, decode, matrix, row_metrics


def numeric_model(packet):
    state = decode(packet['state'])
    assert not state['contacts'] and not state['legacy']
    rows = state['rows']
    ids = sorted({r['slot'][1] for r in rows})
    assert len(ids) == 1 and ids[0] != 0
    body_id = ids[0]
    body = state['bodies'][body_id]
    u = np.r_[body['velocity'], body['spin'], state['dq']]
    columns, equations, initial, offsets, coordinates, bases = [], [], [], [], [], []
    row_indices = []
    for i, r in enumerate(rows):
        n = np.array(r['normal'])
        t = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
        t /= np.linalg.norm(t)
        basis = np.array([n, t, np.cross(n, t)])
        bases.append(basis)
        linear = np.c_[np.eye(3), -cross(r['arm']), -matrix(r['jac'])]
        angular = np.c_[np.zeros((3, 3)), np.eye(3), -matrix(r['angular'])]
        choices = [(0, False)]
        if r['approach_speed'] == 0:
            choices += [(1, False), (2, False)]
            assert r['slot'][0] >= 4  # These fixtures contain jaw rows only.
            choices += [(k, True) for k in range(3)]
        indices = []
        for k, is_angular in choices:
            vector = basis[k]
            response = np.zeros(12)
            if is_angular:
                response[3:6] = matrix(body['inverse_inertia'], 3, 3)@vector
                response[6:] = -matrix(r['spin_response']).T@vector
            else:
                response[:3] = body['inverse_mass']*vector
                response[3:6] = matrix(body['inverse_inertia'], 3, 3)@np.cross(r['arm'], vector)
                response[6:] = -matrix(r['response']).T@vector
            indices.append(len(columns))
            columns.append(response)
            equations.append(vector@(angular if is_angular else linear))
            initial.append(float(vector@r['torque' if is_angular else 'impulse']))
            offsets.append(r['approach_speed'] if k == 0 and not is_angular else 0.)
            coordinates.append((i, k, is_angular))
        row_indices.append(indices)
    y, g = np.array(columns).T, np.array(equations)
    p0, a = np.array(initial), np.array(offsets)
    return state, rows, body_id, body, u, y, g, p0, a, coordinates, bases, row_indices


def prototype(packet):
    state, rows, body_id, body, u, y, g, p0, a, coordinates, bases, row_indices = numeric_model(packet)
    free = u-y@p0
    active_rows = [bool(p0[idx[0]] > 0 or (g@u+a)[idx[0]] < 0) for idx in row_indices]
    active = np.array([j for enabled, idx in zip(active_rows, row_indices, strict=True) if enabled for j in idx])
    k = g@y
    ka = k[np.ix_(active, active)]
    diagonal = np.sqrt(np.diag(ka))
    h = ka/np.outer(diagonal, diagonal)
    base = free+y[:, active]@p0[active]
    rhs = -(g[active]@base+a[active])/diagonal
    begin = perf_counter()
    scaled_delta, _, rank, singular = np.linalg.lstsq(h, rhs, rcond=None)
    elapsed = perf_counter()-begin
    p = np.zeros_like(p0)
    p[active] = p0[active]+scaled_delta/diagonal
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
    feasibility = []
    c = g@candidate_u+a
    for i, (row, basis, indices) in enumerate(zip(candidate['rows'], bases, row_indices, strict=True)):
        normal = basis[0]
        impulse, torque = np.array(row['impulse']), np.array(row['torque'])
        load = float(normal@impulse)
        tangential = impulse-normal*load
        spin_normal = float(normal@torque)
        excess = dict(normal_negative=max(0., -load),
            normal_velocity_m_s=float(c[indices[0]])*.001,
            complementarity_native=load*float(c[indices[0]]),
            tangential_cone=max(0., float(np.linalg.norm(tangential))-load) if row['approach_speed'] == 0 else float(np.linalg.norm(tangential)),
            rolling_cone=max(0., float(np.linalg.norm(torque-normal*spin_normal))-.5*load),
            twisting_cone=max(0., abs(spin_normal)-5*load))
        feasibility.append(dict(row=i, slot=row['slot'], assumed_loaded=active_rows[i], **excess))
    delta_body_v = np.zeros(3)
    delta_body_w = np.zeros(3)
    delta_arm = np.zeros(6)
    for before, after in zip(rows, candidate['rows'], strict=True):
        dp = np.array(after['impulse'])-before['impulse']
        dt = np.array(after['torque'])-before['torque']
        delta_body_v += body['inverse_mass']*dp
        delta_body_w += matrix(body['inverse_inertia'], 3, 3)@(np.cross(before['arm'], dp)+dt)
        delta_arm -= matrix(before['response']).T@dp+matrix(before['spin_response']).T@dt
    accounted = np.r_[delta_body_v, delta_body_w, delta_arm]
    return dict(kind='one coupled sticking-branch prototype, not an engine solver',
        original_rows=len(rows), retained_coordinates=len(p), assumed_loaded_rows=active_rows,
        dense_block_shape=list(h.shape), dense_solves=1, dense_solve_rank=int(rank),
        dense_solve_singular_values=singular.tolist(), dense_solve_wall_s=elapsed,
        physical_scalar_sweeps_added=0, cone_clipping_performed=False,
        max_loaded_equality_velocity_native=float(np.max(np.abs(c[active]))),
        max_component_momentum_response_error=float(np.max(np.abs((candidate_u-u)-accounted))),
        row_feasibility=feasibility, before=row_metrics(state), after=row_metrics(candidate),
        original_normalized_impulses=p0.tolist(), candidate_normalized_impulses=p.tolist(),
        resulting_generalized_velocities=candidate_u.tolist(),
        quality_settings_changed=False,
        limitations='Assumed loaded/sticking set only; nonzero cone excess invalidates this branch. SVD default rank cutoff is numerical linear algebra, not a native physics tolerance. A dense solve is extra algebraic work, not a claim of free or faster convergence. No full-task or geometry-admission fix.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('packets', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = []
    for path in args.packets:
        result = prototype(json.loads(path.read_text()))
        result['input'] = str(path)
        records.append(result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('before', 'after', 'original_normalized_impulses', 'candidate_normalized_impulses', 'resulting_generalized_velocities', 'dense_solve_singular_values')}))
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')
