"""The GPU side of the interactive simulator (page and physics: session 7e294574, app lego-play). Asks the app for work, renders what the wrist camera sees, lets the model decide.
usage: play_worker.py FOLDER        test without the app: play_worker.py --file REQUEST.npz ANSWER.npz
Loads the model at the first request; after IDLE seconds without one the process begins anew, so all its memory is free. While the file PLAY-OFF exists, and in the Gallery's hours, it answers nothing.
A request: info {id, kind act|look, episode, first, model best|rl, pile, pile_sha256, recording, command, target, goal, frame, seed}, arrays as in the messages of the episode server. An answer: info {id, error, model, seconds}, arrays targets [16, 6], image_wrist."""
import calendar
import io
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback

W = Path(__file__).resolve().parent
os.environ.setdefault('CODE', os.environ['CODES'] + '/code-closing')
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np

ROOT, PLANNER = Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER'])
BEST, IDLE, WORLDS = 'night-2/weights-1006-mean', 300, 3  # 58 of the 148 (Dec 30); turn-mix-6 had 40.
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


RUNS, WHOLE = ('night-*', 'lessons-*', 'rl-sft-*', 'rl-test-*'), ('model.pt', 'mask_head.pt', 'entity_config.json', 'metadata.json')
CHOSEN = W / 'play-chosen.json'  # {weights, note}: shown as the newest until another run than this one saves something later.
NOTES = {BEST: 'night-2, step 1006', 'turn-mix-7/training/averaged': 'round 8'}


def newest():
    """The mean saved last by any training run, whatever run it is. metadata.json is written last, so a folder that is still being written has none, or an older one."""
    found = []
    for run in RUNS:
        for folder in (ROOT / 'outputs').glob(f'{run}/weights-*-mean'):
            try:
                times = [(folder / name).stat().st_mtime for name in WHOLE]
            except OSError:
                continue
            if times[-1] >= times[0]:
                found.append((times[-1], str(folder.relative_to(ROOT / 'outputs'))))
    try:
        chosen, since = json.loads(CHOSEN.read_text())['weights'], CHOSEN.stat().st_mtime
        if all((ROOT / 'outputs' / chosen / name).exists() for name in WHOLE):
            found = [(at, name) for at, name in found if at > since and name.split('/')[0] != chosen.split('/')[0]] or [(since, chosen)]
    except (OSError, ValueError, KeyError):
        pass
    return max(found)[1] if found else 'turn-mix-7/training/averaged'


def note(weights):
    """For the page: which run and how far."""
    if weights in NOTES:
        return NOTES[weights]
    try:
        chosen = json.loads(CHOSEN.read_text())
        if chosen['weights'] == weights:
            return chosen['note']
    except (OSError, ValueError, KeyError):
        pass
    run, _, name = weights.partition('/')
    return f"{run}, {'cycle' if run.startswith('rl-') else 'step'} {name.split('-')[1]}"


class Tries:
    """Which weights a try began with: it keeps them to its end, also when newer ones come or the worker begins anew."""
    FILE = W / 'play-tries.json'

    def __init__(self):
        try:
            self.of = json.loads(self.FILE.read_text())
        except (OSError, ValueError):
            self.of = {}

    def weights(self, info):
        if info.get('model') != 'rl':
            return BEST
        name, seed = str(info['episode']), int(info.get('seed') or 0)
        old = self.of.get(name)
        old = old if isinstance(old, dict) else dict(weights=old, seed=None)
        # The app counts its names from the beginning again after a restart: a name with another seed, or a look that begins, is another try.
        another = old['seed'] not in (None, seed) or info.get('first') and name.startswith('look')
        if old['weights'] is None or another or not (ROOT / 'outputs' / old['weights'] / 'metadata.json').exists():
            self.of.pop(name, None)
            self.of[name] = old = dict(weights=newest(), seed=seed)
            self.of = dict(list(self.of.items())[-50:])
            part = self.FILE.with_suffix('.part')
            part.write_text(json.dumps(self.of))
            part.replace(self.FILE)
        return old['weights']


def gallery():
    hour = time.gmtime().tm_hour
    return (W / 'PLAY-OFF').exists() or hour < 5 and not (W / 'PLAY-ON').exists()


def walls_of(told, recorded):
    """The same walls as the recording's, in the same order, only moved; or none at all, an open table (Matt, Dec 31)."""
    if not len(told):
        return []
    if len(told) != len(recorded):
        raise ValueError(f'static_boxes: {len(told)} walls, the recording has {len(recorded)}')
    found = []
    for new, old in zip(told, recorded):
        centre, half, turn = (np.asarray(x, float) for x in new[:3])
        if centre.shape != (3,) or half.shape != (3,) or turn.shape != (4,) or not all(np.isfinite(x).all() for x in (centre, half, turn)) or abs(np.linalg.norm(turn) - 1) > 1e-3:
            raise ValueError('static_boxes: each [centre, half size, unit wxyz]')
        if not np.allclose(half, old[1], atol=1e-6):
            raise ValueError('static_boxes: a wall has another size than in the recording')
        found.append([centre.tolist(), half.tolist(), (turn / np.linalg.norm(turn)).tolist()])
    return found


class Told:
    """A recording's scene with another command. Its poses are never used."""

    def __init__(self, trajectory, info):
        self._of, self.command = trajectory, dict(phrase=info['command'], target_index=int(info['target']), goal_xy=info.get('goal'))
        if info['command'] == 'place':
            self.command['goal_point'] = 'resting box centre'
        self.target_part = trajectory.parts[self.command['target_index']]['part_id']
        if info.get('static_boxes') is not None:  # The robot's base stands elsewhere: the walls in its frame now, [centre, half size, wxyz] as in a recording. Otherwise the recording's own.
            self.static_boxes = walls_of(info['static_boxes'], trajectory.static_boxes)

    def __getattr__(self, name):
        return getattr(self._of, name)


class Player:
    def __init__(self, weights):
        import torch
        from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
        from so101.rollout_policy import BatchPolicy

        torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
        self.torch, self.weights = torch, weights
        for file in (ROOT / 'outputs' / weights).iterdir():  # Once through in big pieces: from the file as needed it comes in tiny ones, minutes long when others use the drive.
            with file.open('rb', buffering=0) as read:
                while read.read(1 << 25):
                    pass
        plain, torch.load = torch.load, lambda *a, **k: plain(*a, **dict(k, mmap=True))  # Read from the file as needed: no copy of 1.8 GB beside the RL run.
        try:
            self.loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
        finally:
            torch.load = plain
        if os.environ.get('FULL') == '1':
            self.loaded[0].float()
        self.loaded[0].eval()
        # The mask: the head reads the picture's features and the action part's last thoughts of the same pass, so it costs next to nothing.
        from so101.control_model.mask_head import attach_mask_head
        attach_mask_head(self.loaded[0], torch.load(ROOT / 'outputs' / weights / 'mask_head.pt', map_location='cpu', weights_only=True))
        self.thought = {}
        self.loaded[0].model.action_out_proj.register_forward_pre_hook(lambda module, args: self.thought.update(action=args[0].detach()))
        self.policy, self.worlds, self.beliefs = BatchPolicy(self.loaded, sizes=(1,)), {}, {}

    def world(self, info):
        from so101.control_model.live_policy import LivePolicy
        from so101.control_model.seen_command import Errors
        from so101.rollout_policy import World
        from so101.trajectory_data import load_trajectory

        key = json.dumps([info['recording'], info['command'], info['target'], info.get('goal'), info.get('static_boxes')])
        if key not in self.worlds:
            if not re.fullmatch(r'pile_\d+/traj_[0-9a-f]+', info['recording']):
                raise ValueError('recording: pile_NNNN/traj_...')
            told = Told(load_trajectory(PLANNER / 'data/trajectories' / info['recording']), info)
            if info.get('pile_sha256') not in (None, told.doc['pile_sha256']):
                raise ValueError('the recording shows another pile')
            world = object.__new__(World)  # As World.__init__, with the command told.
            world.view = LivePolicy((None, self.loaded[1], self.loaded[2]), told, errors=Errors())
            world.provider = world.view.dataset.wrist_rgb_provider
            world.provider.queue_uint8, world.pile = True, told.doc['pile_sha256']
            while len(self.worlds) >= WORLDS:
                del self.worlds[next(iter(self.worlds))]
            self.worlds[key] = world
        return self.worlds[key]

    def mask(self):
        """How sure the model is, per pixel of the picture, that this is the piece it was told; 0 to 1. Only for the page."""
        try:
            from so101.control_model.mask_head import predicted_mask
            with self.torch.no_grad():
                logits = predicted_mask(self.loaded[0].model, self.thought['action'][:1])
                return self.torch.nn.functional.interpolate(logits[:1, None].float().sigmoid(), (240, 320), mode='bilinear')[0, 0].cpu().numpy().astype(np.float32)
        except Exception:
            say('no mask', traceback.format_exc())

    def colours(self, world):
        """The colour most of each piece's surface has, sRGB. Only for the page, so nothing depends on it."""
        if not hasattr(world, 'colours'):
            try:
                library, world.colours = world.provider.scene.renderer.library, []
                for part in world.view.live.parts:
                    triangles, uv, *_ = library.part(part['part_id'], part['frame'])
                    column = np.floor(uv[:, 0, 0] * library.palette.SIZE).astype(int)
                    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
                    world.colours.append(library.palette.data[0, np.bincount(column, area).argmax()])
                linear = np.clip(world.colours, 0, 1)
                world.colours = np.round(255 * np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)).astype(np.uint8)
            except Exception:
                say('no colours', traceback.format_exc())
                world.colours = None
        return world.colours

    def answer(self, info, arrays):
        from types import SimpleNamespace

        from so101.control_model.seen_command import Errors
        from so101.rollout_policy import known_by_now

        began, world = time.time(), self.world(info)
        name = info['episode']
        if info.get('first'):
            self.beliefs.pop(name, None)
        elif name not in self.beliefs:
            return dict(id=info['id'], restart=True), {}  # Begun before the model was loaded; the app sends it again with everything since its beginning.
        limits = world.view.limits
        seed = int(np.random.SeedSequence([int(info['seed']), int(info['frame'])]).generate_state(1)[0]) & 0x7fffffff  # The app sends one seed a try. As in the tests every decision draws its own noise; the same every time would repeat an unlucky draw.
        belief = known_by_now(self.beliefs, SimpleNamespace(name=name), arrays, limits, Errors())
        while len(self.beliefs) > 8:
            del self.beliefs[next(iter(self.beliefs))]
        sample = world.look(int(info['frame']), seed, arrays['joints'], arrays['previous_applied'], arrays['arm_poses'], arrays['body_poses'], belief, name)
        rendered, found = time.time(), dict(image_wrist=np.asarray(sample['images'])[0].transpose(1, 2, 0))
        if (colours := self.colours(world)) is not None:
            found['colors'] = colours
        chunks, _ = self.policy.decide([sample], [seed])  # For a look too: the mask is what this plan aims at.
        if info['kind'] == 'act':
            found['targets'] = self.policy.targets(chunks[0], arrays['previous_applied'][-1], limits)
        if (mask := self.mask()) is not None:
            found['mask'] = mask
        return dict(id=info['id'], error=None, model=self.weights, seconds=dict(render=round(rendered - began, 3), model=round(time.time() - rendered, 3))), found


def unpack(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    return json.loads(str(arrays.pop('info'))), arrays


def pack(info, arrays):
    out = io.BytesIO()
    np.savez(out, info=np.array(json.dumps(info)), **arrays)
    return out.getvalue()


def handle(player, info, arrays, tries):
    """The answer, and the player that gave it, loaded if need be."""
    try:
        weights = tries.weights(info)
        if player is None or player.weights != weights:
            player = None
            began, player = time.time(), Player(weights)
            say('loaded', weights, round(time.time() - began, 1), 's')
        return player, *player.answer(info, arrays)
    except Exception as problem:
        say(traceback.format_exc())
        return player, dict(id=info.get('id'), error=f'{type(problem).__name__}: {problem}'[:400]), {}


def main(folder):
    """Messages in a folder both sides see: job-ID.npz (one at a time; gone when no longer wanted), answer-ID.npz, status.json from here, wanted.json {idle_s, at} from the app."""
    folder, player, last, told, answered, tries = Path(folder), None, time.time(), (None, 0.), None, Tries()

    def write(name, data):
        part = folder / f'.{name}.partial'
        part.write_bytes(data)
        part.replace(folder / name)

    def status(state, **more):
        nonlocal told
        if state != told[0] or time.time() - told[1] > 15:  # Said again, so that silence means the worker is gone.
            write('status.json', json.dumps(dict(state=state, at=time.time(), models={'best': dict(note=note(BEST)), 'rl': dict(note=note(newest()))}, **more)).encode())
            told = state, time.time()

    def anew():
        os.execv(sys.executable, [sys.executable, '-W', 'ignore', *sys.argv])  # All memory is free afterwards.

    while True:
        try:
            if gallery():
                own = (W / 'PLAY-OFF').read_text().strip() if (W / 'PLAY-OFF').exists() else ''
                status('gallery', until=own or time.strftime('%-I:%M %p', time.localtime(calendar.timegm((*time.gmtime()[:3], 5, 0, 0)))).lower() + ' at the latest')
                if player:
                    anew()
                time.sleep(5)
                continue
            status('ready' if player else 'off', model=player.weights if player else None)
            try:
                wanted = json.loads((folder / 'wanted.json').read_text())
                idle = wanted['idle_s'] if time.time() - wanted['at'] < 60 else float('inf')
            except (OSError, ValueError, KeyError):
                idle = float('inf')
            if player and min(idle, time.time() - last) > IDLE:
                say('idle, begins anew')
                anew()
            job = next((path for path in sorted(folder.glob('job-*.npz')) if path.name != answered), None)
            if job is None or idle == float('inf'):
                time.sleep(.05 if player else .5)
                continue
            try:
                info, arrays = unpack(job.read_bytes())
            except FileNotFoundError:
                continue
            over = threading.Event()
            if player is None or info.get('first'):  # Only then other weights can be wanted.
                if player is None:
                    status('loading')

                def alive():  # Jan 1: a slow disk kept it silent for 4 minutes, and the page took it for dead.
                    while not over.wait(10):
                        try:
                            write('status.json', json.dumps(dict(state='loading', at=time.time(), models={'best': dict(note=note(BEST)), 'rl': dict(note=note(newest()))})).encode())
                        except OSError:
                            pass
                voice = threading.Thread(target=alive, daemon=True)
                voice.start()
            else:
                voice = None
            try:
                player, answer, found = handle(player, info, arrays, tries)
            finally:
                over.set()
                if voice:
                    voice.join()
                told = None, 0.  # The next status is written at once.
            if job.exists():  # Otherwise it's no longer wanted.
                write('answer-' + job.name[4:], pack(answer, found))
            answered, last = job.name, time.time()
        except OSError as problem:  # The folder is away for a moment.
            say(type(problem).__name__, problem)
            time.sleep(5)


if __name__ == '__main__':
    if sys.argv[1] == '--file':
        info, arrays = unpack(Path(sys.argv[2]).read_bytes())
        player = None
        for i in range(3):
            began = time.time()
            player, answer, found = handle(player, info, arrays, Tries())
            say(answer, {k: v.shape for k, v in found.items()}, 'in all', round(time.time() - began, 2), 's')
        import torch
        say('graphics memory GB', round(torch.mps.driver_allocated_memory() / 1e9, 2))
        Path(sys.argv[3]).write_bytes(pack(answer, found))
    else:
        main(*sys.argv[1:])
