"""Videos of planner_takeover.py's results: at each decision, the policy's plan and the planner's over each other.

usage: render_takeover.py DATA RUN OUT NAME [NAME ...] [--speed .5] [--most 13] [--sheet]

RUN is the output folder of planner_takeover.py. For each decision both hands start from the same state and each is
carried out in the engine for the 1.63 s of a plan. The policy's is orange, the planner's blue, each half transparent; where
both are in the same place the picture turns purple. Only the forearm and the hand are drawn. The outside camera looks from
the same side during a video, chosen from 24 so that the piece and the space between the jaws are seen best, and moves
smoothly to keep both hands and the piece in the picture. The small picture is the wrist image the policy was given at this
decision; where the attempt has none, the same view drawn plainly. Of attempts with more than ``--most`` decisions every
second or third is shown, and the video says so. ``--sheet`` also writes a picture with one frame of each decision.
"""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sys

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from so101.pose_picture import PosePicture, blend, edge
from so101.trajectory_data import load_trajectory

WIDTH, HEIGHT, SIDE = 960, 720, 320
POLICY, PLANNER, TARGET = (255, 112, 20), (30, 100, 255), (20, 175, 55)
GOOD, BAD, INK, FAINT, PAPER = (22, 135, 60), (200, 40, 40), (30, 33, 38), (110, 115, 123), (250, 250, 248)
ROWS, CARRIED = 50, 15
FPS, HOLD_FIRST, HOLD_LAST, TURN = 30, 12, 24, 10  # Frames a decision's first and last picture stays, and rows in which the camera moves on.
NEAREST, FARTHEST = .27, .75
HOW = {'straight': 'planner goes straight to it', 'as recorded': 'planner goes above it, then down', 'carry on': 'planner closes and lifts'}


def how(row, sites, phases):
    """What the planner does, in a few words, from its measured motion before the jaws close."""
    if row['kind'] in HOW:
        return HOW[row['kind']]
    way = sites[:max(1, int(np.argmax(phases == 'close')))]
    rise = (way[:, 2].max() - way[0, 2]) * 1e3
    if row['kind'] == 'back up':
        return f'planner backs up {rise:.0f} mm first'
    return 'planner shifts at this height' if rise < 3 else f'planner shifts, rising {rise:.0f} mm'


FONTS = '/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf'


def font(size, bold=False):
    return ImageFont.truetype(FONTS.format('-Bold' if bold else ''), size)


def hand_angle(a, b):
    return math.degrees(2 * math.acos(min(1., abs(float(np.dot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b)))))


class Decision:
    """Both hands' poses at one decision, one row a camera frame."""

    def __init__(self, row, kept, target):
        k = row['decision']
        self.row, self.hands = row, [dict(bodies=kept[f'policy_body_poses_{k}'], links=kept[f'policy_arm_poses_{k}'], site=kept[f'policy_site_{k}'], colour=POLICY)]
        if row['success']:
            rows = np.minimum(np.arange(ROWS), len(kept[f'site_{k}']) - 1)
            self.how = how(row, kept[f'site_{k}'], kept[f'phase_{k}'])
            self.hands.append(dict(bodies=kept[f'body_poses_{k}'][rows], links=kept[f'arm_poses_{k}'][rows], site=kept[f'site_{k}'][rows], colour=PLANNER))
        self.frame(target)

    def frame(self, target):
        """Where the camera should look and from how far, to have the piece and both hands in the picture all the time."""
        points = np.concatenate([part for hand in self.hands for part in (hand['site'], hand['bodies'][[0, -1], target, :3])])
        low, high = points.min(0), points.max(0)
        self.middle = (low + high) / 2 + [0, 0, .016]  # The hand rises above its fingertips.
        self.distance = float(np.clip(.22 + 1.35 * np.linalg.norm(high - low), NEAREST, FARTHEST))

    def apart(self, i):
        a, b = self.hands
        return np.linalg.norm(a['site'][i] - b['site'][i]) * 1e3, hand_angle(a['links'][i, 4, 3:], b['links'][i, 4, 3:])


def choose_side(picture, decisions):
    """Azimuth and elevation from which the piece and the space between the jaws are seen best, and no hand hides the piece."""
    near = [d for d in decisions if d.distance < .45] or decisions
    shown = near[::max(1, len(near) // 4)][:5]
    turns = [d.row['toward'][3:] for d in shown]
    closing_ways = [math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)) for w, x, y, z in turns]  # The way the jaws close, seen from above.
    jaw_geoms, plate_geoms = ([picture.model.geom(name).id for name in names] for names in (['arm42'], ['arm37', 'arm38', 'arm39']))
    best = None
    for elevation in (-24, -38):
        for azimuth in range(0, 360, 30):
            seen = []
            for d, way in zip(shown, closing_ways):
                picture.look(d.middle, d.distance, azimuth, elevation)
                across = abs(math.sin(math.radians(azimuth) - way))  # 1 where one looks through between the open jaws.
                for hand in d.hands:
                    picture.pose(hand['bodies'][ROWS // 2], hand['links'][ROWS // 2])
                    which = picture.which()
                    jaw, plate = (np.isin(which, geoms).sum() for geoms in (jaw_geoms, plate_geoms))
                    # The plate that carries the wrist camera hides the fingers from one side.
                    seen.append((.3 + across) * math.sqrt((which == picture.target_geom).sum() * jaw) * jaw / (jaw + plate + 1))
            score = np.mean(seen) + 2 * np.min(seen)
            if best is None or score > best[0]:
                best = score, azimuth, elevation
    return best[1:]


def overlay(picture, decision, i):
    drawn = []
    for hand in decision.hands:
        picture.pose(hand['bodies'][i], hand['links'][i], np.array(hand['colour']) / 255)
        drawn.append((picture.picture(), np.isin(picture.which(), list(picture.moving)), hand))
    if len(drawn) == 1:  # Alone, a hand is half transparent too.
        drawn.append((picture.picture(arm=False), None, None))
    image = blend([d[0] for d in drawn])
    for _, mask, hand in drawn:
        if hand:
            edge(image, mask, hand['colour'])
            line = np.round(picture.pixels(hand['site']) * 8).astype(int)
            cv2.polylines(image, [line], False, (255, 255, 255), 5, cv2.LINE_AA, 3)
            cv2.polylines(image, [line], False, hand['colour'], 2, cv2.LINE_AA, 3)
            cv2.circle(image, tuple(line[i]), 6 * 8, (255, 255, 255), -1, cv2.LINE_AA, 3)
            cv2.circle(image, tuple(line[i]), 4 * 8, hand['colour'], -1, cv2.LINE_AA, 3)
    return image


def side(title, wrist, decisions, now, i, step):
    """The column beside the picture: what is what, and how this decision stands."""
    page = Image.new('RGB', (SIDE, HEIGHT), PAPER)
    draw, decision = ImageDraw.Draw(page), decisions[now]
    row = decision.row
    page.paste(Image.fromarray(wrist), (0, 0))
    draw.text((12, 219), 'what the model saw at this decision', font=font(12), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    draw.text((16, 250), title[0], font=font(18, True), fill=INK)
    draw.text((16, 274), title[1], font=font(13), fill=FAINT)
    for y, colour, words in ((302, POLICY, "the model's plan"), (325, PLANNER, "the planner's plan"), (348, TARGET, 'the piece to grasp')):
        draw.rounded_rectangle((16, y, 34, y + 16), 4, fill=colour)
        draw.text((44, y - 1), words, font=font(15), fill=INK)
    draw.line((16, 378, SIDE - 16, 378), fill=(215, 215, 212))
    draw.text((16, 386), f"{row['time_s']:.1f} s", font=font(32, True), fill=INK)
    draw.text((16, 426), f"into the attempt, decision {row['decision'] + 1} of {decisions[-1].total}", font=font(14), fill=INK)
    if row['success']:
        draw.text((16, 452), 'Planner succeeds too' if decisions[-1].won else 'Can still be saved', font=font(21, True), fill=GOOD)
        draw.text((16, 480), decision.how, font=font(15), fill=INK)
        mm, degrees = decision.apart(i)
        draw.text((16, 508), f'{mm:.0f} mm', font=font(26, True), fill=INK)
        draw.text((140, 508), f'{degrees:.0f}°', font=font(26, True), fill=INK)
        draw.text((16, 541), f'hands apart after {i / FPS:.1f} s of 1.6 s', font=font(15), fill=INK)
    else:
        draw.text((16, 452), 'Not saved', font=font(21, True), fill=BAD)
        draw.text((16, 480), 'nothing the planner tried worked', font=font(15), fill=INK)
    left, right, y = 16, SIDE - 16, 578
    mark, here = (left + (right - left) * k / (ROWS - 1) for k in (CARRIED, i))
    draw.rounded_rectangle((left, y, right, y + 8), 4, fill=(222, 222, 219))
    draw.rounded_rectangle((left, y, max(here, left + 8), y + 8), 4, fill=INK)
    draw.line((mark, y - 5, mark, y + 13), fill=INK, width=2)
    draw.text((left, y + 13), 'carried out', font=font(14), fill=INK)
    draw.text((mark + 8, y + 13), 'only planned', font=font(14), fill=INK)
    size = min(20, (right - left) / len(decisions))
    for k, other in enumerate(decisions):
        box = (left + k * size, 624, left + (k + 1) * size - 3, 624 + 16)
        draw.rounded_rectangle(box, 3, fill=GOOD if other.row['success'] else BAD)
        if k == now:
            draw.rounded_rectangle((box[0] - 2, box[1] - 4, box[2] + 2, box[3] + 4), 4, outline=INK, width=2)
    draw.text((left, 648), 'green: planner succeeds' if decisions[-1].won else 'green: can still be saved', font=font(16), fill=INK)
    shown = f"every {('second', 'third', 'fourth')[step - 2]} decision shown" if step > 1 else 'every decision shown'
    draw.text((left, 670), shown, font=font(16), fill=INK)
    draw.text((left, 692), 'half speed', font=font(16), fill=INK)
    return np.asarray(page)


class Film:
    """An H.264 file, written frame by frame."""

    def __init__(self, path, width, height):
        self.container = av.open(str(path), 'w', options={'movflags': '+faststart'})
        self.stream = self.container.add_stream('libx264', rate=FPS)
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, 'yuv420p'
        self.stream.options = {'preset': 'medium', 'crf': '20'}

    def write(self, frame):
        self.container.mux(self.stream.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')))

    def close(self):
        self.container.mux(self.stream.encode())
        self.container.close()


def video(args, name, title):
    done = json.loads((args.run / f'{name}.json').read_text())
    recording = load_trajectory(args.data / 'trajectories' / done['attempt']['recording'])
    target, seen = recording.command['target_index'], None
    step = math.ceil(len(done['decisions']) / args.most)
    with np.load(args.run / f'{name}.npz', allow_pickle=False) as file:
        decisions = [Decision(row, file, target) for row in done['decisions'][::step]]
    decisions[-1].total, decisions[-1].won = len(done['decisions']), done['attempt'].get('success')
    if done['attempt'].get('plans'):
        with np.load(done['attempt']['plans'], allow_pickle=False) as file:
            seen = file['images'] if 'images' in file.files else None
    sheet = []
    with closing(PosePicture(recording.parts, recording.static_boxes, target, WIDTH, HEIGHT)) as picture:
        azimuth, elevation = choose_side(picture, decisions)
        partial = args.out / f'.{name}.partial.mp4'
        with closing(Film(partial, WIDTH + SIDE, HEIGHT)) as out:
            before = decisions[0]
            for now, decision in enumerate(decisions):
                if seen is None:
                    picture.pose(decision.hands[0]['bodies'][0], decision.hands[0]['links'][0])
                    wrist = cv2.resize(picture.wrist(), (SIDE, 240), interpolation=cv2.INTER_AREA)
                else:
                    wrist = np.ascontiguousarray(seen[decision.row['decision'], -1].transpose(1, 2, 0))
                for i in range(ROWS) if not args.sketch else (32,):
                    u = min(1., i / TURN)
                    u = u * u * (3 - 2 * u)
                    picture.look(before.middle + (decision.middle - before.middle) * u, before.distance + (decision.distance - before.distance) * u, azimuth, elevation)
                    frame = np.hstack([overlay(picture, decision, i), side(title, wrist, decisions, now, i, step)])
                    for _ in range(round(1 / args.speed) + {0: HOLD_FIRST, ROWS - 1: HOLD_LAST}.get(i, 0)):
                        out.write(frame)
                    if i == 32:
                        sheet.append(frame)
                before = decision
    partial.chmod(0o644)
    partial.rename(args.out / f'{name}.mp4')
    if args.sheet:
        small = [cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA) for frame in sheet]
        small += [np.full_like(small[0], 255)] * (-len(small) % 3)
        cv2.imwrite(str(args.out / f'{name}-sheet.png'), np.vstack([np.hstack(small[i:i + 3]) for i in range(0, len(small), 3)])[..., ::-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('names', nargs='+', help='NAME or NAME=heading|line below it')
    parser.add_argument('--speed', type=float, default=.5)
    parser.add_argument('--most', type=int, default=14, help='decisions in one video')
    parser.add_argument('--sheet', action='store_true')
    parser.add_argument('--sketch', action='store_true', help='one frame of each decision only, to judge the view')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for item in args.names:
        name, _, words = item.partition('=')
        heading, _, below = words.partition('|')
        video(args, name, (heading or name, below))
        print(args.out / f'{name}.mp4', flush=True)


if __name__ == '__main__':
    sys.exit(main())
