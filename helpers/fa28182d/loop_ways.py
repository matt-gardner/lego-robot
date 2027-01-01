"""loop.py OUT SRC FROM STEP: what the loop's planner of the tree SRC does from moments of training recordings, in rc6, with a checksum of every way's orders. Also whole recordings planned anew."""
import hashlib, json, os, sys, time
out, src = sys.argv[1], sys.argv[2]
sys.path[:0] = [src + '/src', src + '/scripts']
from pathlib import Path
import numpy as np
import so101
assert list(so101.__path__)[0].startswith(src + '/')
from so101 import arm_planner as planner, command_continuation, demo_recorder, grasp_continuation as grasping
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory
D = Path('/mnt/data/lego-planner-takeover/data')
W = Path('/mnt/data/lego-planner-takeover/work')
barred = set((W / 'banned-any-size.txt').read_text().split()) | set((W / 'barred-never.txt').read_text().split()) | {'pile_0305', 'pile_0798'}
ask_only = lambda name: int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5 == 0
MOMENTS = dict(grasp=[('approach', .8), ('descend', .5), ('close', .3)], place=[('approach', .8), ('descend', .4), ('lift', .7), ('transport', .5), ('place', .3)], push=[('approach', .8), ('descend', .5), ('push', .4)])
demo_recorder.SETTLE_LIMIT = 900.
demo_recorder.ATTEMPT_LIMIT = 300.
demo_recorder.engine(wheels='/mnt/dockyard/lego-robot-data/data/engine')
rng, jobs, had = np.random.default_rng(7), [], {c: 0 for c in MOMENTS}
names = sorted(p.name for p in (D / 'trajectories').iterdir() if p.name.startswith('pile_'))
for name in rng.permutation(names):
    if name in barred or ask_only(name):
        continue
    for path in sorted((D / 'trajectories' / name).glob('traj_*/trajectory.json')):
        doc = json.loads(path.read_bytes())
        c = doc['command']['phrase']
        if c in had and had[c] < 15 and doc['success'] is True and not doc['sft_exclusion'] and 'engine' in doc:
            jobs.append((c, path.parent, MOMENTS[c][had[c] % len(MOMENTS[c])]))
            had[c] += 1
            break
    if min(had.values()) == 15:
        break
done = {json.loads(l)['name'] for l in open(out)} if os.path.exists(out) else set()
f = open(out, 'a')
arm = planner.Arm(str(next((D / 'robot').glob('robot-6d84c235*.json'))))
for command, folder, (phase, offset) in jobs[int(sys.argv[3])::int(sys.argv[4])]:
    name = f'{command}-{folder.parent.name}-{phase}'
    if name in done:
        continue
    c, tries, row = time.process_time(), [], dict(name=name)
    try:
        recording = load_trajectory(folder)
        start = PreparedStart(arm, recording, dict(phase=phase, offset_s=offset, occurrence=0), build=dict(native_sha256=demo_recorder.ENGINE_SHA256, settings=demo_recorder.ENGINE_SETTINGS), prove=False)
        slot, target, goal = Slot(), recording.command['target_index'], recording.command['goal_xy']
        arm.slanted = command == 'place'
        trial = slot.begin(start)
        pressed = bool(grasping.both_jaws_press(trial.demo.recorder))
        begin = lambda: command_continuation.start_command(slot.begin(start), command, target, goal, True)
        row.update(pieces=len(recording.pile.part_bytes), pressed=pressed)
        for report, going in command_continuation.goings(command, begin, pressed=pressed, lifted=pressed and float(trial.demo.pose[2] - trial.demo.start[2]) > .01):
            orders = np.array(going.recorder.requested[going.from_tick:], float)
            tries.append(dict(ok=report['success'], why=report.get('why'), kind=report['kind'], ticks=len(orders), orders=hashlib.sha256(orders.tobytes()).hexdigest()[:16]))
            if len(tries) == 10:
                break
    except Exception as error:
        row['error'] = f'{type(error).__name__}: {error}'[:200]
    f.write(json.dumps(dict(row, tries=tries, cpu=round(time.process_time() - c, 1))) + '\n')
    f.flush()
