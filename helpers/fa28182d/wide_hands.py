"""Does finger_room refuse hands that fit's own finger test would take? Wide random hands on training piles, with and without a shover."""
import json, math, os, sys
import numpy as np
from scipy.spatial import cKDTree
import turn_data
import new_starts
from pathlib import Path
from so101 import arm_planner as planner, grasp_continuation as grasping, finger_room
from so101.pile_state import load_pile
D = Path('/mnt/data/lego-planner-takeover/data')
barred = set(Path('/mnt/data/lego-planner-takeover/work/banned-any-size.txt').read_text().split()) | set(Path('/mnt/data/lego-planner-takeover/work/barred-never.txt').read_text().split())
arm, rng = new_starts.begin(D), np.random.default_rng(5)
names = [name for name in json.loads(Path(__file__).with_name('wide_hands_piles.json').read_text()) if name not in barred]


def takes(arm, obstacles, option):
    """What fit asks of the fingers, without the grid."""
    site, turn, lean = option[1:4]
    meets = arm.contact(site, turn, obstacles.own)
    if meets is None:
        return False
    fingers = arm.shover or arm
    jaws = [*(planner.OPENINGS + meets), arm.opened]
    return any(meets + planner.OPENINGS[1] - 1e-9 <= jaw <= arm.opened + .1 and not any(fingers.hand_hits(site - lean[:, 2] * fingers.touch, turn, float(j), obstacles.beside) for j in np.linspace(jaw, meets, 4)) for jaw in jaws)


for by in (None, .004, .010):
    arm.shover = None if by is None else arm.shoving(by)
    asked = refused = wrong = taken = 0
    for name in names:
        pile = load_pile(D / 'piles' / name)
        scene = planner.place_scene(pile.part_bytes, pile.poses, [], 0, 0., .22, float(rng.uniform(-3, 3)))
        for target in rng.permutation(len(pile.poses))[:6]:
            cloud, obstacles = scene.clouds[target], grasping.Obstacles(scene, target)
            rows = []
            for _ in range(192):
                pitch, heading = rng.uniform(math.radians(-88), math.radians(45)), rng.uniform(-math.pi, math.pi)
                lean = arm.lean(np.r_[math.atan2(*scene.centre(target)[1::-1]), arm.home[1:]], pitch)
                turn = lean @ planner.rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
                rows.append((0., cloud[rng.integers(len(cloud))] + rng.normal(0, .004, 3), turn, lean, heading, pitch))
            options = finger_room.numbered(rows)
            for option in options:
                free, _ = obstacles.may_hold(arm, option)
                asked += 1
                if option.number % 8 and free:
                    continue
                fits = takes(arm, obstacles, option)
                taken += fits and free
                refused += not free
                wrong += fits and not free
    print('shover', by, 'hands', asked, 'refused by the grid', refused, 'of these fit would take', wrong, '| of every eighth other hand fit takes', taken, flush=True)

# The same list asked again after the shover was exchanged.
stale = new = 0
for name in names[:4]:
    pile = load_pile(D / 'piles' / name)
    scene = planner.place_scene(pile.part_bytes, pile.poses, [], 0, 0., .22, 0.)
    for target in range(0, len(pile.poses), 7):
        obstacles = grasping.Obstacles(scene, target)
        arm.shover = None
        seed, options = grasping.recorded_grasps(arm, scene, target, np.r_[scene.centre(target), arm.site(arm.home)[3:]], finer=False)
        for option in options:
            obstacles.may_hold(arm, option)
        arm.shover = arm.shoving(.010)
        for option in options[:400]:
            if not obstacles.may_hold(arm, option)[0]:
                new += 1
                stale += takes(arm, obstacles, option)
print('same list after the shover was exchanged: refused', new, 'of these fit would take', stale)
