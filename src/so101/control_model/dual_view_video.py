"""Side-by-side videos of recorded motion: the wrist view the model gets, and a fixed view across the table.

Both are path-traced from the recorded poses by the training renderer; the wrist image is the training image.
The boxes are drawn on top. In the wrist view they are the ones the model receives: a box whose centre is
outside is still drawn where it enters the image, and one that is behind the camera, entirely outside or
unknown is named in words instead.
"""
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from so101.control_model.dense_wrist import LiveWristScene
from so101.control_model.live_amodal import LiveAmodal
from so101.review_piles import H264Writer
from so101.wrist_renderer import rotations

WIDTH, HEIGHT, BAR = 640, 480, 44  # One view, and the caption above both.
MAGENTA, GREEN, WHITE, GREY = (255, 40, 230), (40, 235, 70), (255, 255, 255), (170, 170, 170)
NAMES = ('piece', 'goal')


class TableCamera:
    """A pinhole camera that stays put, with its own point-to-pixel projection."""

    def __init__(self, origin, target, fov):
        import mitsuba as mi

        self.origin = np.asarray(origin, float)
        back = self.origin - target
        back /= np.linalg.norm(back)
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        self.basis, self.focal = np.stack([right, np.cross(back, right), back], 1), HEIGHT / 2 / np.tan(np.deg2rad(fov) / 2)
        self.sensor = mi.load_dict({
            'type': 'perspective', 'fov': float(fov), 'fov_axis': 'y', 'near_clip': .001, 'far_clip': 10.,
            'to_world': mi.ScalarTransform4f.look_at(origin=self.origin.tolist(), target=np.asarray(target, float).tolist(), up=[0, 0, 1]),
            'film': {'type': 'hdrfilm', 'width': WIDTH, 'height': HEIGHT, 'pixel_format': 'rgb', 'rfilter': {'type': 'box'}},
            'sampler': {'type': 'independent'}})

    def pixels(self, points):
        x, y, z = ((np.asarray(points, float) - self.origin) @ self.basis).T
        return np.stack([WIDTH / 2 + self.focal * x / -z, HEIGHT / 2 - self.focal * y / -z], 1)

    def sees_lamp(self, profile):
        """Whether the lamp hangs in the picture. From behind it is black."""
        import mitsuba as mi

        lamp = np.array(mi.ScalarTransform4f.look_at(origin=profile['key_origin'], target=[.22, 0, -.003], up=[0, 1, 0]).matrix, float)
        x, y = np.meshgrid(np.linspace(0, WIDTH, 41), np.linspace(0, HEIGHT, 31))
        way = np.stack([(x.ravel() - WIDTH / 2) / self.focal, (HEIGHT / 2 - y.ravel()) / self.focal, -np.ones(x.size)], 1) @ self.basis.T
        start, way = (self.origin - lamp[:3, 3]) @ lamp[:3, :3], way @ lamp[:3, :3]
        with np.errstate(divide='ignore', invalid='ignore'):
            far = -start[2] / way[:, 2]
            hit = np.abs(start + far[:, None] * way)[:, :2] <= profile['key_half_size'] * 1.02
        return bool(((far > 0) & hit.all(1)).any())


def piece_points(scene, amodal, frame):
    pose = scene._bodies[frame, scene.target_index]
    return amodal.hull @ rotations(pose[3:]).T + pose[:3]


def choose_camera(scene, amodal, frames):
    """Of cameras around the table, the one that sees most of the piece and goal over the recording, framed on pile, goal and hand."""
    import drjit as dr
    import mitsuba as mi

    around = [scene._bodies[frames][:, scene.target_index, :3], scene._links[frames][:, 3:5, :3].reshape(-1, 3)]
    if scene.goal is not None:
        around.append(scene.goal[None])
    around = np.concatenate([a.reshape(-1, 3) for a in around])
    pile = scene._bodies[0, :, :3]
    near = pile[np.linalg.norm(pile[:, :2] - np.median(pile[:, :2], 0), axis=1) < .16]
    shown = np.concatenate([around, near, [[0., 0., .12]]])  # The last point is the arm's shoulder.
    middle = (shown.min(0) + shown.max(0)) / 2
    middle[2] = .06
    cameras = []
    for height in (.38, .55):
        for angle in np.deg2rad(np.arange(0, 360, 30)):
            origin = middle + [.62 * np.cos(angle), .62 * np.sin(angle), height]
            wide = TableCamera(origin, middle, 40.)
            offsets = (np.abs(wide.pixels(shown) - [WIDTH / 2, HEIGHT / 2]) / wide.focal).max(0)
            fov = 2 * np.rad2deg(np.arctan(1.12 * max(offsets[1], offsets[0] * HEIGHT / WIDTH)))
            cameras.append(TableCamera(origin, middle, np.clip(fov, 24., 58.)))
    cameras = [camera for camera in cameras if not camera.sees_lamp(scene.renderer.profile)] or cameras
    seen = np.zeros(len(cameras))
    for frame in frames:
        scene._show()
        scene.renderer.pose(scene._bodies[frame], scene._links[frame])
        points = piece_points(scene, amodal, frame)
        points = points[:: max(1, len(points) // 40)]
        weight = np.full(len(points), 1. / len(points))
        if scene.goal is not None:
            points, weight = np.concatenate([points, amodal.disk[::128] + [0, 0, .001]]), np.r_[weight, np.full(8, .3 / 8)]
        for i, camera in enumerate(cameras):
            way = points - camera.origin
            far = np.linalg.norm(way, axis=1)
            way = (way / far[:, None]).astype(np.float32)
            ray = mi.Ray3f(mi.Point3f(*camera.origin.tolist()), mi.Vector3f(way.T))
            hit = np.array(scene.renderer.scene.ray_intersect_preliminary(ray).t)
            seen[i] += weight @ (np.where(np.isfinite(hit), hit, 99.) > far - .004)
    dr.sync_thread()
    return cameras[int(seen.argmax())], float(seen.max() / len(frames) / (1.3 if scene.goal is not None else 1.))


def wrist_box(features, points, origin, basis):
    """Corners of a box the model gets, in wrist-view pixels, or words for why it is not drawn."""
    if features is None:
        return None, 'box unknown'
    if ((np.asarray(points) - origin) @ basis)[:, 2].min() > 0:  # The camera looks along its negative axis.
        return None, 'behind the camera'
    cx, cy, size, c, s = features
    spread = np.hypot(c, s)
    corners = cv2.boxPoints(((cx * 320, cy * 240), (400 * (size + spread), 400 * (size - spread)), float(np.rad2deg(np.arctan2(s, c) / 2))))
    corners = corners * [WIDTH / 320, HEIGHT / 240]
    frame = np.array([[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]], np.float32)
    inside, _ = cv2.intersectConvexConvex(corners.astype(np.float32), frame)
    return (corners, None) if inside > 0 else (None, 'outside the image')


def outline(image, corners, colour):
    corners = np.round(np.asarray(corners) * 8).astype(int)
    cv2.polylines(image, [corners], True, (0, 0, 0), 4, cv2.LINE_AA, 3)
    cv2.polylines(image, [corners], True, colour, 2, cv2.LINE_AA, 3)


def text(image, words, x, y, colour=WHITE, scale=.5, right=False):
    if right:
        x -= cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
    cv2.putText(image, words, (int(x), y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, words, (int(x), y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def render_video(recording, path, *, every=1, samples=128, notes=(), hold_s=0., time_s=None):
    """Write one H.264 file in real time and return how much of the piece the table view sees, from 0 to 1.

    ``recording`` is a trajectory or anything with its parts, poses and command. ``notes`` are (words, colour) for the caption.
    """
    import drjit as dr
    import mitsuba as mi

    scene = LiveWristScene(recording)
    renderer, amodal, count = scene.renderer, LiveAmodal(scene), len(scene._bodies)
    camera, seen = choose_camera(scene, amodal, np.unique(np.linspace(0, count - 1, 10).round().astype(int)))
    table = dr.freeze(lambda world, sensor, seed: mi.render(world, sensor=sensor, spp=samples, seed=seed), limit=4)
    time_s = recording['time_s'] if time_s is None else time_s
    title = f'{scene.phrase.upper()}   part {scene.target_part}   {len(scene.parts)} pieces in the pile'
    frames = list(range(0, count, every))
    if frames[-1] != count - 1:
        frames.append(count - 1)
    path = Path(path)
    partial = path.with_name('.' + path.stem + '.partial.mp4')
    with closing(H264Writer(partial, fps=30 / every, width=2 * WIDTH, height=HEIGHT + BAR, crf=19)) as video:
        for frame in frames:
            scene.start_wrist(frame)
            across = table(renderer.scene, camera.sensor, dr.opaque(mi.UInt32, frame))
            wrist = cv2.resize(scene.render_wrist(frame), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
            across = renderer.image(across).copy()
            if np.ptp(across, axis=(0, 1)).max() <= 2:  # The same rare fault that render_wrist repairs for its own image.
                scene.start_wrist(frame)
                across = renderer.image(table(renderer.scene, camera.sensor, dr.opaque(mi.UInt32, frame))).copy()
            origin, basis = renderer.camera(scene._links[frame])
            shapes = [piece_points(scene, amodal, frame), amodal.disk]
            for i, features in enumerate(amodal.boxes(scene, frame, allow_missing=True, signed=True)):
                colour = (MAGENTA, GREEN)[i]
                corners, words = wrist_box(features, shapes[i], origin, basis)
                if corners is None:
                    text(wrist, f'{NAMES[i]}: {words}', 10, 24 + 20 * i, colour)
                else:
                    outline(wrist, corners, colour)
                outline(across, cv2.boxPoints(cv2.minAreaRect(camera.pixels(shapes[i]).astype(np.float32))), colour)
            text(wrist, 'wrist camera', 10, HEIGHT - 12, GREY)
            text(across, 'table view', 10, HEIGHT - 12, GREY)
            bar = np.zeros((BAR, 2 * WIDTH, 3), np.uint8)
            text(bar, title, 10, 28, scale=.6)
            x = WIDTH + 10
            for words, colour in notes:
                text(bar, words, x, 28, colour)
                x += cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)[0][0] + 18
            text(bar, f'{time_s[frame]:.1f} s', 2 * WIDTH - 10, 28, scale=.6, right=True)
            picture = np.vstack([bar, np.hstack([wrist, across])])
            video.write(picture)
        for _ in range(round(hold_s * 30 / every)):
            video.write(picture)
    partial.chmod(0o644)
    partial.rename(path)
    return seen
