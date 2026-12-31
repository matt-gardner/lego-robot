"""The page moves the arm by itself (page/arm.js), so it must agree with the engine. Runs in node, with the real robot model."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip('scipy')

ROBOT = Path('/mnt/dockyard/lego-robot-data/data/robot/robot-6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176.json')
PAGE = Path(__file__).parents[1] / 'src/so101/play/page/arm.js'
SCRIPT = """
import {readFileSync} from "fs";
import {armAt, drag, leanAt} from "%s";
const {chain, joints} = JSON.parse(readFileSync(0));
const start = [0, 0, 0, 0, 0, .2], from = armAt(chain, start).hand, lean = leanAt(chain, start), path = [];
let q = start;
for (let i = 0; i <= 60; i++) {  // From rest down to the table, then round the robot.
  const u = Math.min(1, i / 30), angle = Math.max(0, i - 30) / 25, goal = [.22 * Math.cos(angle), .22 * Math.sin(angle), .03];
  const target = from.map((value, k) => value + (goal[k] - value) * u);
  q = drag(chain, q, target, lean, from[2]);
  path.push({q, target});
}
console.log(JSON.stringify({arms: joints.map(q => armAt(chain, q)), path, lean: leanAt(chain, q)}));
"""


def test_the_page_moves_the_arm_as_the_engine_does():
    if not shutil.which('node') or not ROBOT.is_file():
        pytest.skip('needs node and the robot model')
    pytest.importorskip('legophys')
    from so101 import arm_planner as planner
    from so101.play.table import chain

    arm = planner.Arm(str(ROBOT))
    limits = np.asarray(arm.world.arm_limits(), float)
    joints = np.random.default_rng(0).uniform(limits[:, 0], limits[:, 1], (40, 6))
    told = subprocess.run(['node', '--input-type=module', '-e', SCRIPT % PAGE], input=json.dumps(dict(chain=chain(arm), joints=joints.tolist())), capture_output=True, text=True, check=True)
    said = json.loads(told.stdout)
    for q, seen in zip(joints, said['arms']):
        poses, there = np.asarray(arm.world.arm_fk(q.tolist()), float), np.array(seen['poses'])
        np.testing.assert_allclose(there[:, :3], poses[:, :3], atol=1e-7)
        np.testing.assert_allclose(np.abs((there[:, 3:] * poses[:, 3:]).sum(1)), 1, atol=1e-9)
        np.testing.assert_allclose(seen['hand'], arm.site(q)[:3], atol=1e-7)
    way = np.array([step['q'] for step in said['path']])
    hands = np.array([arm.site(q)[:3] for q in way])
    assert np.linalg.norm(hands - [step['target'] for step in said['path']], axis=1).max() < .001
    assert np.abs(np.diff(way, axis=0)).max() < .5 and (way[:, 4:] == way[0, 4:]).all()  # No sudden flip, and the twist and the gripper stay.
    assert abs(said['lean']) < .05 and planner.rotation(arm.site(way[-1])[3:])[2, 2] > .99  # The hand points straight down by then.
