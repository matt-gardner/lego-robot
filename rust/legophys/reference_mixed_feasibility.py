"""At most two bounded reference methods; no runtime/native integration."""
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import mujoco as mj
import numpy as np
import scipy
from scipy.optimize import least_squares, minimize
from legophys.mjcf_scene import load

from check_frozen_grasp import decode, matrix, row_metrics
from prototype_mixed_block import numeric_model
from prototype_mixed_newton import encode, fixed_point, solve as original_newton_control


class SearchDeadline(Exception):
    pass


class Model:
    def __init__(self, packet):
        (self.state, self.rows, self.body_id, self.body, self.u, self.y, self.g,
         self.p0, self.a, self.coordinates, self.bases, self.indices) = numeric_model(packet)
        self.packet = packet
        self.free = self.u-self.y@self.p0
        self.k = self.g@self.y
        self.scale = np.sqrt(np.diag(self.k))
        self.free_c = self.g@self.free+self.a

    def candidate(self, p):
        state = copy.deepcopy(self.state)
        velocity = self.free+self.y@p
        body = state['bodies'][self.body_id]
        body['velocity'], body['spin'], state['dq'] = velocity[:3].tolist(), velocity[3:6].tolist(), velocity[6:].tolist()
        for row in state['rows']:
            row['impulse'], row['torque'] = [0., 0., 0.], [0., 0., 0.]
        for value, (i, axis, angular) in zip(p, self.coordinates, strict=True):
            key = 'torque' if angular else 'impulse'
            state['rows'][i][key] = (np.array(state['rows'][i][key])+self.bases[i][axis]*value).tolist()
        packet = copy.deepcopy(self.packet)
        packet['state'] = encode(state)
        return state, velocity, packet


def verify(model, p, template):
    state, velocity, packet = model.candidate(p)
    metrics = row_metrics(state)
    eps = np.finfo(float).eps
    cones = []
    response = np.zeros(12)
    absolute_response = np.zeros(12)
    for old, row in zip(model.rows, state['rows'], strict=True):
        n, impulse, torque = map(np.array, (row['normal'], row['impulse'], row['torque']))
        load = float(n@impulse)
        tangent = impulse-n*load
        axial = float(n@torque)
        angular_scale = max(1., np.linalg.norm(torque), 5*abs(load))
        linear_scale = max(1., np.linalg.norm(impulse), abs(load))
        excess = dict(normal=max(0., -load),
            tangent=max(0., float(np.linalg.norm(tangent))-load) if row['approach_speed'] == 0 else float(np.linalg.norm(tangent)),
            rolling=max(0., float(np.linalg.norm(torque-n*axial))-.5*load),
            twisting=max(0., abs(axial)-5*load))
        limits = dict(normal=128*eps*linear_scale, tangent=128*eps*linear_scale,
                      rolling=128*eps*angular_scale, twisting=128*eps*angular_scale)
        cones.append(dict(slot=row['slot'], excess=excess, floating_roundoff_bounds=limits,
                          feasible_to_roundoff=all(excess[k] <= limits[k] for k in excess)))
        dp, dt = impulse-old['impulse'], torque-old['torque']
        contribution = np.r_[model.body['inverse_mass']*dp,
            matrix(model.body['inverse_inertia'], 3, 3)@(np.cross(old['arm'], dp)+dt),
            -matrix(old['response']).T@dp-matrix(old['spin_response']).T@dt]
        response += contribution
        absolute_response += np.abs(contribution)
    momentum_error = np.abs((velocity-model.u)-response)
    momentum_bound = 128*eps*np.maximum(1., np.abs(model.u)+np.abs(velocity)+absolute_response)
    projected = max(max(r['linear_fixed_point_defect_solver_units'], r['angular_fixed_point_defect_solver_units'] or 0.) for r in metrics)
    saved = template.save()
    begin = perf_counter()
    native = json.loads(template.replay_frozen_local_constraints(json.dumps(packet)))
    elapsed = perf_counter()-begin
    assert template.save() == saved
    curve = decode(native['iterations'])
    valid = all(c['feasible_to_roundoff'] for c in cones) and bool(np.all(momentum_error <= momentum_bound))
    valid = valid and projected <= 1e-6 and curve[0] <= 1e-6
    return dict(admissible_solution_witness=bool(valid), original_native_first_sweep=curve[0],
        native_validation_iterations=len(curve), native_validation_wall_s=elapsed,
        native_later_output_used_as_solution=False, raw_row_projection_max=projected,
        cones=cones, component_momentum_errors=momentum_error.tolist(),
        momentum_roundoff_bounds=momentum_bound.tolist(), row_metrics=metrics,
        candidate_packet=packet)


def method_a(model, template):
    begin = perf_counter()
    deadline = begin+90.
    preferred = tuple(model.p0[idx[0]] > 0 for idx in model.indices)
    masks = list(itertools.product((False, True), repeat=len(model.rows)))
    masks.sort(key=lambda mode: (sum(a != b for a, b in zip(mode, preferred)), tuple(not x for x in mode)))
    records = []
    for mode in masks:
        if perf_counter() >= deadline:
            return dict(method='A explicit loaded/sticking regimes', witness=False, stop='90s_fixture_deadline', wall_s=perf_counter()-begin, records=records)
        active = np.array([j for flag, idx in zip(mode, model.indices) if flag for j in idx], dtype=int)
        p_part = np.zeros_like(model.p0)
        if len(active):
            diagonal = model.scale[active]
            h = model.k[np.ix_(active, active)]/np.outer(diagonal, diagonal)
            rhs = -(model.free_c[active]+model.k[np.ix_(active, active)]@model.p0[active])/diagonal
            u, singular, vt = np.linalg.svd(h, full_matrices=True)
            cutoff = np.finfo(float).eps*max(h.shape)*singular[0]
            rank = int(np.sum(singular > cutoff))
            correction = vt[:rank].T@((u[:, :rank].T@rhs)/singular[:rank])
            p_part[active] = model.p0[active]+correction/diagonal
            null = np.zeros((len(model.p0), len(active)-rank))
            numerical_scale = max(1., np.linalg.norm(diagonal*p_part[active]))
            null[active] = (vt[rank:].T/diagonal[:, None])*numerical_scale
        else:
            rank, null = 0, np.zeros((len(model.p0), 0))
        calls = dict(objective=0, objective_jacobian=0, constraints=0, constraint_jacobian=0)
        def guard():
            if perf_counter() >= deadline:
                raise SearchDeadline()
        def constraints(z, derivative=False):
            guard()
            calls['constraint_jacobian' if derivative else 'constraints'] += 1
            p = p_part+null@z
            values, jacobians = [], []
            c = model.free_c+model.k@p
            for i, (flag, idx) in enumerate(zip(mode, model.indices)):
                n = idx[0]
                pressure_scale = max(1., abs(model.p0[n]), abs(p_part[n]))
                if not flag:
                    velocity_scale = max(1., abs(model.free_c[n]))
                    values.append(c[n]/velocity_scale)
                    jacobians.append((model.k[n]@null)/velocity_scale)
                    continue
                values.append(p[n]/pressure_scale)
                jacobians.append(null[n]/pressure_scale)
                if len(idx) == 1:
                    continue
                for coordinate, divisor in ((idx[1:3], 1.), (idx[4:6], .5)):
                    v = p[coordinate]
                    norm = np.linalg.norm(v)
                    gradient = v/norm if norm else np.zeros(len(v))
                    values.append((p[n]-norm/divisor)/pressure_scale)
                    jacobians.append((null[n]-gradient@null[coordinate]/divisor)/pressure_scale)
                values.append((p[n]-abs(p[idx[3]])/5.)/pressure_scale)
                jacobians.append((null[n]-np.sign(p[idx[3]])*null[idx[3]]/5.)/pressure_scale)
            return np.array(jacobians) if derivative else np.array(values)
        def objective(z):
            guard()
            calls['objective'] += 1
            return .5*float(z@z)
        def gradient(z):
            guard()
            calls['objective_jacobian'] += 1
            return z
        start = perf_counter()
        z = np.zeros(null.shape[1])
        stop, iterations = 'unique_affine_sticking_candidate', 0
        try:
            if len(z):
                solution = minimize(objective, z, jac=gradient, method='SLSQP',
                    constraints=[dict(type='ineq', fun=constraints, jac=lambda x: constraints(x, True))],
                    options=dict(maxiter=1000, ftol=1e-12, disp=False))
                z = solution.x
                stop, iterations = str(solution.message), int(solution.nit)
            candidate = p_part+null@z
            check = verify(model, candidate, template)
            record = dict(loaded_rows=list(mode), nullspace_dimension=null.shape[1], affine_rank=rank,
                iterations=iterations, stop=stop, calls=calls, wall_s=perf_counter()-start,
                loaded_affine_velocity_max=float(np.max(np.abs((model.free_c+model.k@candidate)[active]))) if len(active) else 0.,
                verification=check)
            records.append(record)
            if check['admissible_solution_witness']:
                return dict(method='A explicit loaded/sticking regimes', witness=True, stop='validated_witness', wall_s=perf_counter()-begin, records=records)
        except SearchDeadline:
            records.append(dict(loaded_rows=list(mode), stop='90s_fixture_deadline', calls=calls, wall_s=perf_counter()-start))
            break
    return dict(method='A explicit loaded/sticking regimes', witness=False,
                stop='bounded_regime_search_inconclusive', wall_s=perf_counter()-begin, records=records)


def method_b(model, template):
    begin = perf_counter()
    deadline = begin+90.
    calls = dict(residual=0, jacobian=0)
    best = [float('inf'), model.scale*model.p0]
    def evaluate(z, derivative=False):
        if perf_counter() >= deadline:
            raise SearchDeadline()
        calls['jacobian' if derivative else 'residual'] += 1
        p = z/model.scale
        residual, jacobian = fixed_point(p, model.free_c, model.k, model.indices, model.rows)
        value = model.scale*residual
        norm = float(np.linalg.norm(value))
        if norm < best[0]:
            best[:] = norm, z.copy()
        return jacobian*np.outer(model.scale, 1/model.scale) if derivative else value
    try:
        solution = least_squares(evaluate, model.scale*model.p0, jac=lambda z: evaluate(z, True),
            method='trf', tr_solver='exact', x_scale='jac', loss='linear',
            max_nfev=5000, ftol=1e-14, xtol=1e-14, gtol=1e-14)
        candidate = solution.x/model.scale
        stop = str(solution.message)
        optimizer = dict(success=bool(solution.success), nfev=int(solution.nfev), njev=int(solution.njev),
                         optimality=float(solution.optimality), cost=float(solution.cost))
    except SearchDeadline:
        candidate, stop, optimizer = best[1]/model.scale, '90s_fixture_deadline_best_iterate_only', None
    check = verify(model, candidate, template)
    return dict(method='B trust-region-reflective original projection root', witness=check['admissible_solution_witness'],
        stop=stop, optimizer=optimizer, calls=calls, wall_s=perf_counter()-begin, verification=check,
        precision='oracle numerical1e-14 stops only; original native/cone/momentum acceptance unchanged',
        settings=dict(max_nfev=5000, seconds=90, method='trf', tr_solver='exact', x_scale='jac', loss='linear'))


def compact(result):
    if isinstance(result, list):
        return [compact(v) for v in result]
    if isinstance(result, dict):
        return {k:compact(v) for k,v in result.items() if k not in ('candidate_packet', 'row_metrics', 'cones')}
    return result


def run(paths, trace_path, valid_cache_log, output):
    trace = json.loads(trace_path.read_text())
    collection = trace_path.parents[2]
    result = dict(kind='bounded standalone reference feasibility, not a production solver', scipy_version=scipy.__version__,
        methods_limit=2, fixed_native_tolerance=1e-6, native_integration=False,
        falsifier='No witness without original native FIRST sweep, per-row law/cone and momentum checks. Optimizer success or no root found is not a feasibility/nonexistence certificate.',
        normalization='sqrt(diagonal captured effective mass) rescales coordinates/residuals only; raw native law checks decide acceptance',
        prewarm_boundary='Original retained row set only. No changed-candidate-admission replay or full-grasp qualification.', records=[])
    final = None
    for line in valid_cache_log.read_text().splitlines():
        if line.startswith('frozen-local-end 1265 '):
            final = json.loads(line.split(' ', 2)[2])
    assert final is not None
    control = original_newton_control(final)
    assert control['dense_solves'] == 0 and control['candidate_packet'] == final
    result['ordinary_valid_cache_exact_noop_control'] = True
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        template, _, _, _ = load(collection/'families'/Path(trace['entry']['root']).name/'model.xml',
            collection.parents[1]/'assets/robot-model/assets', trace['rows'][0]['pre_qpos'])
        for path in paths:
            packet = json.loads(path.read_text())
            model = Model(packet)
            a = method_a(model, template)
            record = dict(input=str(path), input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), method_a=a)
            print(json.dumps(dict(input=path.name, method='A', witness=a['witness'], stop=a['stop'], wall_s=a['wall_s'], regimes=len(a['records']))), flush=True)
            if not a['witness']:
                b = method_b(model, template)
                record['method_b'] = b
                print(json.dumps(dict(input=path.name, method='B', witness=b['witness'], stop=b['stop'], calls=b['calls'], wall_s=b['wall_s'],
                    native_first=b['verification']['original_native_first_sweep'], raw_row_projection=b['verification']['raw_row_projection_max'])), flush=True)
            result['records'].append(record)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('packets', type=Path, nargs='+')
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--valid-cache-log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.packets, args.trace, args.valid_cache_log, args.output)
