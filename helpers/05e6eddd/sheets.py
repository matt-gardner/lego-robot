"""Random contact sheets for judging by eye. usage: sheets.py ROWS_DIR OUT_DIR [COUNT] [FAMILY...]

Each case: what the wrist camera sees at the decision (piece outlined green, goal red, way of the hand in the next 1.7 s orange),
then from outside the decision with that way, 1.7 s later, and the end of the work before the hand leaves. Seed 20261226.
"""
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from analyse import load
from extract import DATA, camera, wrist_which
from so101 import arm_planner as planner
from so101.pose_picture import PosePicture, Shapes
from so101.trajectory_data import load_trajectory

W, H, BAR = 320, 240, 34
WAY, GOAL, PIECE = (240, 120, 20), (210, 30, 30), (10, 150, 40)


def project(points, origin, basis, fovy):
    xyz = (np.asarray(points, float) - origin) @ basis
    focal = H / 2 / math.tan(math.radians(fovy) / 2)
    good = xyz[:, 2] < -.005
    return np.c_[W / 2 - focal * xyz[:, 0] / xyz[:, 2], H / 2 + focal * xyz[:, 1] / xyz[:, 2]], good


def line(image, uv, good, colour):
    for a, b, ok in zip(uv, uv[1:], good[1:] & good[:-1]):
        if ok and np.abs(np.r_[a, b]).max() < 3000:
            cv2.line(image, tuple(np.round(a * 8).astype(int).tolist()), tuple(np.round(b * 8).astype(int).tolist()), colour, 2, cv2.LINE_AA, 3)


def tile(r, shapes):
    rec = load_trajectory(Path(r['folder']), piles=DATA / 'piles', robots=DATA / 'robot')
    bodies, links, phase = rec['body_poses_xyz_wxyz'].astype(float), rec['arm_poses_xyz_wxyz'].astype(float), rec['phase']
    k = min(int(np.searchsorted(rec.observation_ticks, r['decision_tick'])), len(bodies) - 1)
    work = [i for i in range(k + 1, len(phase)) if phase[i] == 'retract' and phase[i - 1] != 'retract']  # Where the hand begins to leave. A decision may lie in the retreat from an earlier stroke.
    end = min(work[-1], len(bodies) - 1) if work else len(bodies) - 1
    picture = PosePicture(rec.parts, rec.static_boxes, r['target'], W, H, fine=False, shapes=shapes)
    try:
        picture.pose(bodies[k], links[k])
        wrist = picture.wrist()
        mask = wrist_which(picture) == picture.target_geom
        outlines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(wrist, outlines, -1, PIECE, 1, cv2.LINE_AA)
        origin, basis = camera(picture)
        a = np.linspace(0, 2 * math.pi, 40)
        goal = None if not r['goal'] else np.c_[r['goal'][0] + .009 * np.cos(a), r['goal'][1] + .009 * np.sin(a), np.full(40, -.0025)]
        if goal is not None:
            line(wrist, *project(goal, origin, basis, picture.rig['wrist_fovy']), GOAL)
        line(wrist, *project(r['hands'][:, :3], origin, basis, picture.rig['wrist_fovy']), WAY)
        hand, piece = r['hands'][0, :3], r['piece'][:3]
        points = np.vstack([r['hands'][:, :3], piece[None], *([[[*r['goal'], 0.]]] if r['goal'] else [])])
        middle, spread = (points.min(0) + points.max(0)) / 2, np.linalg.norm(np.ptp(points, axis=0))
        best = None
        for azimuth in range(100, 261, 40):
            picture.look(middle, float(np.clip(.26 + 1.2 * spread, .34, .8)), azimuth, -34)
            count = int((picture.which() == picture.target_geom).sum())
            if best is None or count > best[0]:
                best = count, azimuth
        picture.look(middle, float(np.clip(.26 + 1.2 * spread, .34, .8)), best[1], -34)
        shown = [wrist]
        for number, row in enumerate((k, min(k + 50, len(bodies) - 1), end)):
            picture.pose(bodies[row], links[row])
            image = picture.picture()
            for points_, colour in ((goal, GOAL), (r['hands'][:, :3] if number == 0 else None, WAY)):
                if points_ is not None:
                    line(image, picture.pixels(points_), np.ones(len(points_), bool), colour)
            shown.append(image)
    finally:
        picture.close()
    page = np.full((BAR, 4 * W, 3), 255, np.uint8)
    first = f"{r['id'][:9]} {r['folder'][-20:-12]} {r['command']} {r['kind']} | {r.get('made') or ''} {r.get('stage') or ''} {r.get('differs') or ''}"
    second = f"goal {r.get('from_goal_mm', float('nan')):.0f} mm off, piece up {r['bottom_mm']:.0f} mm, {r['pixels']} px, on top {r['covered']}, jaw {r['jaw'][3 * 5]:+.0f} / {r['jaw'][-1]:+.0f} deg after 0.5 / 1.7 s, whole {r['ends_at']:.1f} s, {'>'.join(p for p in r['phases'] if p not in ('retract', 'rest'))}"
    for i, text in enumerate((first, second)):
        cv2.putText(page, text, (4, 14 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([page, np.hstack(shown)])


def main():
    rows, _ = load(sys.argv[1])
    out, count = Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 20
    out.mkdir(parents=True, exist_ok=True)
    shapes = Shapes()
    for name in sorted({r['family'] for r in rows}):
        if len(sys.argv) > 4 and not any(name.startswith(f) for f in sys.argv[4:]):
            continue
        some = sorted((r for r in rows if r['family'] == name), key=lambda r: r['id'])
        chosen = [some[i] for i in np.random.default_rng(20261226).permutation(len(some))[:count]]
        tiles = [tile(r, shapes) for r in chosen]
        for page in range(0, len(tiles), 5):
            path = out / f"{name.replace(' ', '-').replace('/', '-').replace(',', '')}-{page // 5 + 1}.jpg"
            cv2.imwrite(str(path), np.vstack(tiles[page:page + 5])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(path, flush=True)


if __name__ == '__main__':
    main()
