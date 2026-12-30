// Where the arm is at given joints, and the joints that bring its hand somewhere. No drawing here, and no asking the server:
// the arm must follow the mouse at once. Poses are x, y, z, qw, qx, qy, qz; `chain` is what table.py's `chain` tells.
const LEAN_COUNTS = .01;  // Metres that one radian of leaning the hand otherwise weighs against missing the point.
const FOLLOWING = 4;  // Joints that bring the hand somewhere. The twist and the gripper stay as they are.

const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
export const minus = (a, b) => add(a, b, -1);
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const both = (a, b) => [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
const about = (axis, angle) => [Math.cos(angle / 2), ...axis.map(x => x * Math.sin(angle / 2))];
function turned(q, v) {
  const u = [q[1], q[2], q[3]], t = cross(u, v).map(x => 2 * x);
  return add(add(v, t, q[0]), cross(u, t));
}

/** `point` of the frame `pose`, seen from the table, and back. */
export const out = (pose, point) => add(pose, turned(pose.slice(3), point));
export const into = (pose, point) => turned([pose[3], -pose[4], -pose[5], -pose[6]], minus(point, pose));

export const limited = (chain, joints) => joints.map((angle, i) => Math.min(chain.joints[i].limits[1], Math.max(chain.joints[i].limits[0], angle)));

/** The arm at these joints: the pose of every link, each joint's pivot and axis, the point between the fingers and where they point. */
export function armAt(chain, joints) {
  let place = [0, 0, 0], turn = [1, 0, 0, 0];
  const poses = [], pivots = [], axes = [];
  chain.joints.forEach((joint, i) => {
    place = add(place, turned(turn, joint.at));
    turn = both(turn, joint.turn);
    const pivot = add(place, turned(turn, joint.pivot));
    axes.push(turned(turn, joint.axis));
    turn = both(turn, about(joint.axis, joints[i]));
    place = minus(pivot, turned(turn, joint.pivot));
    pivots.push(pivot);
    poses.push([...place, ...turn]);
  });
  const hand = poses[4];
  return {poses, pivots, axes, hand: out(hand, chain.hand.at), fingers: turned(hand.slice(3), chain.hand.fingers)};
}

/** How far the fingers lean outward from straight down, in the plane in which the arm bends. */
function leanOf(arm) {
  const bend = arm.axes[1], outward = [-bend[1], bend[0], 0];  // Straight up times the axis that shoulder, elbow and wrist share.
  return Math.atan2(dot(arm.fingers, outward), -arm.fingers[2]);
}

/** Solve `matrix` x = `right` by elimination; the matrix is small, symmetric and made regular by its caller. */
function solved(matrix, right) {
  const rows = matrix.map((row, i) => [...row, right[i]]), n = rows.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const share = rows[j][i] / rows[i][i];
      for (let k = i; k <= n; k++) rows[j][k] -= share * rows[i][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) x[i] = (rows[i][n] - rows[i].slice(i + 1, n).reduce((sum, value, k) => sum + value * x[i + 1 + k], 0)) / rows[i][i];
  return x;
}

/** Joints near `joints` that bring the point between the fingers to `target`, or as near as the arm can. `lean`: what the fingers should keep of it, which gives way first. */
export function reach(chain, joints, target, lean) {
  let now = [...joints];
  for (let round = 0; round < 40; round++) {
    const arm = armAt(chain, now), miss = [...minus(target, arm.hand), LEAN_COUNTS * (lean - leanOf(arm))];
    if (Math.hypot(...miss) < 2e-5) break;
    const columns = [];
    for (let i = 0; i < FOLLOWING; i++) {
      const [min, max] = chain.joints[i].limits;
      const column = [...cross(arm.axes[i], minus(arm.hand, arm.pivots[i])), LEAN_COUNTS * dot(arm.axes[i], arm.axes[1])];
      const pushes = column.reduce((sum, value, k) => sum + value * miss[k], 0);
      columns.push(now[i] <= min && pushes < 0 || now[i] >= max && pushes > 0 ? [0, 0, 0, 0] : column);  // A joint at its end is no help in that direction.
    }
    const product = (a, b) => a.reduce((sum, value, k) => sum + value * b[k], 0);
    const step = solved(columns.map((a, i) => columns.map((b, j) => product(a, b) + (i === j ? 1e-5 : 0))), columns.map(a => product(a, miss)));
    const largest = Math.max(...step.map(Math.abs)), share = Math.min(1, .25 / Math.max(largest, 1e-9));
    now = limited(chain, now.map((angle, i) => angle + (i < FOLLOWING ? step[i] * share : 0)));
    if (largest < 1e-5) break;
  }
  return now;
}

/** The lean of the hand at these joints, for `reach` to keep. */
export const leanAt = (chain, joints) => leanOf(armAt(chain, joints));

const LOW = .08;  // Metres. A hand that comes down from higher up points straight down by here, as a grasp needs it.

/** What is left of `lean` when a hand that had it at height `before` is brought to height `now`. */
export const tipped = (lean, before, now) => before <= LOW + .02 ? lean : lean * Math.min(1, Math.max(0, (now - LOW) / (before - LOW)));

/** `reach` for a hand that is dragged: from high up it turns down on its way, and rather than stay away from the point it points straight down. */
export function drag(chain, joints, target, lean, before) {
  const miss = found => Math.hypot(...minus(target, armAt(chain, found).hand));
  const kept = reach(chain, joints, target, tipped(lean, before, target[2]));
  if (miss(kept) < .004) return kept;
  const down = reach(chain, joints, target, 0);
  return miss(down) < miss(kept) - .004 ? down : kept;
}
