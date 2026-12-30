"""Phase tables from press.py's JSON lines."""
import json, sys
names = {'arm_prepare': 'arm: contacts, dynamics, rows', 'arm_prep_manifolds': '  - contacts link/piece', 'arm_prep_dynamics': '  - dynamics', 'arm_solve_global': 'solver (all)', 'arm_sweep': '  - arm rows swept',
         'rolling_sweep': '  - rolling rows', 'arm_integrate': 'arm integrate', 'pair_update_with': 'piece contacts: parry', 'pair_tube_refine': 'piece contacts: tubes', 'pair_support_witness': 'piece contacts: support',
         'pair_rows': 'piece rows', 'projection': 'overlap', 'bounds_broadphase': 'boxes', 'writeback_integrate': 'writeback', 'rolling_rows': 'rolling rows built'}
for line in open(sys.argv[1]):
    r = json.loads(line); T = r['ticks'] * .002; st = r['stages']; c = r['counts']
    print(f"{r['case'][:8]}{r['case'][-34:]} n={r['bodies']} {' '.join(r['set'])} real {r['real']} second half {r['second_half']} contacts {r['arm_contacts']} load {r['load']:.0f} depth_um {r['depth_um']} "
          + (f"{r['command']} success {r['success']}/{r['recorded']} python {r['python_share']}" if 'command' in r else ''))
    if st:
        print(f"   rows/tick {c['solver_rows'] / r['ticks']:.0f} pairs/tick {c['candidate_pairs'] / r['ticks']:.0f} sweeps/substep {c['sweeps'] / (4 * r['ticks']):.0f} step_total {st['step_total'][1]:.3f}")
        print('   ' + ', '.join(f"{names[k].strip()} {st[k][1]:.3f}" for k in names if k in st and st[k][1] > .002))
