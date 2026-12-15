"""arm_pick_primitive_after100 replay; dump body BID contacts/velocity per tick in [T0, T1) of the pick phase.
usage: arm_pick_trace.py BID T0 T1 (wheel on PYTHONPATH)"""
import json, os, sys
import numpy as np
import legophys
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
bid, t0, t1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
root = os.path.abspath(os.path.join(FT, '..', '..', '..', 'outputs', 'solid_brick_v1', 'after-100'))
robot = '/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml'
w = legophys.World.primitive_3001()
step = 0
for ev in json.load(open(os.path.join(root, 'drops.json')))['events']:
    target = round(500 * ev['simulation_time_s'])
    w.step(target - step); step = target
    w.add_event(json.dumps(ev['placements']))
w.step(1300)
w.start_pick(robot, accessible=True, paired=True)
print('target', w.pick_state()[0])
w.step(t0)
for t in range(t0, t1):
    try:
        w.step(1)
    except Exception as e:
        print('PANIC at pick tick', t + 1, e); break
    v = np.asarray(w.velocities())[bid - 1]
    c = [r for r in w.current_contacts_with_methods() if bid in r[:2]]
    print(t + 1, 'v %.1f mm/s w %.2f' % (np.linalg.norm(v[:3]) * 1e3, np.linalg.norm(v[3:])), [(r[0], r[1], round(r[2] * 1e3, 3), r[3]) for r in c][:6])
