"""One-off: the connecting edits of the seen command, each an exact replacement that must match once."""
from pathlib import Path

R = Path('/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-seen')
C = 'src/so101/control_model/'
E = [
    # Renderer process and validation: one provider.
    (C + 'dense_wrist_provider.py', "from so101.control_model.live_amodal import LiveAmodal\n", "from so101.control_model.live_amodal import LiveAmodal\nfrom so101.control_model.seen_command import Errors\nfrom so101.control_model.seen_scene import SeenCommand, jaws_of\n"),
    (C + 'dense_wrist_provider.py', "    variant='metal_ad_rgb'\n", "    variant='metal_ad_rgb'\n    seen=None  # ``Errors``: also describe each window's piece and goal as ``seen_command`` does, with these errors.\n"),
    (C + 'dense_wrist_provider.py', "                self.amodal=LiveAmodal(self.scene)\n", "                self.amodal=LiveAmodal(self.scene)\n            self.jaws=jaws_of(trajectory),float(trajectory.joint_limits[5,0])\n"),
    (C + 'dense_wrist_provider.py', "        self._prepare_labels(source,episode,rows,index,end,scene_changed,scene_switched,scene_seconds)\n\n",
     "        self._prepare_labels(source,episode,rows,index,end,scene_changed,scene_switched,scene_seconds)\n        if self.seen is not None:\n            self.describe(rows,index,end,*self.jaws,seed=key,errors=self.seen)\n\n"
     "    def describe(self,rows,index,end,jaws,closed,*,seed,errors=Errors()):\n"
     "        \"\"\"What the policy is told in this window, and what there is to predict; into its first row. The scene must show the recording's states up to the window's end.\"\"\"\n"
     "        command=SeenCommand(self.scene,self.amodal.middle,closed); frame=rows[index]['source_frame']\n"
     "        future,known=command.later([r['source_frame'] for r in rows[index+1:end+1]],errors.least_px)\n"
     "        rows[index].update(seen_now=command.now(frame,command.belief(frame,jaws,errors),seed,errors),seen_future=future,seen_known=known)\n"
     "        return command\n\n"),
    (C + 'dense_render_owner.py', "from .live_amodal import LiveAmodal\n", "from .live_amodal import LiveAmodal\nfrom .seen_command import Errors\nfrom .seen_scene import jaws_of\n"),
    (C + 'dense_render_owner.py', "        self.label_key = scope if reuse else None\n",
     "        self.label_key = scope if reuse else None\n        spot = None\n        if request.get('seen') is not None:  # The scene shows the arm where the picture does, shifted or not.\n"
     "            command = p.describe(rows, 0, 50, jaws_of(trajectory), float(trajectory.joint_limits[5, 0]), seed=request['seen']['attempt'], errors=Errors(**request['seen']['errors']))\n"
     "            if request.get('target_mask') and (shown := command.spot(rows[0]['source_frame'])) is not None:\n                spot = np.packbits(shown).tobytes()\n"),
    (C + 'dense_render_owner.py', "**({'target_mask': mask} if mask is not None else {}), labels=rows", "**({'target_mask': mask} if mask is not None else {}), **({'goal_mask': spot} if spot is not None else {}), labels=rows"),
    # Loader.
    (C + 'rolling_native_loader.py', "          'command_center_valid')\n", "          'command_center_valid')\nSEEN = 'seen_now', 'seen_future', 'seen_known'  # In a window's first row, where the policy is told what ``seen_command`` says.\n"),
    (C + 'rolling_native_loader.py', "            row.update({k: label[k] for k in LABELS})\n", "            row.update({k: label[k] for k in LABELS}, **{k: label[k] for k in SEEN if k in label})\n"),
    (C + 'rolling_native_loader.py', "    def submit(self, slot, ordinal, index, pile_id, seed, off_path_seed=None):\n",
     "    def submit(self, slot, ordinal, index, pile_id, seed, off_path_seed=None, attempt=None):\n        \"\"\"``attempt`` names what the fixed errors of a seen command belong to: windows with the same name get the same ones. The recording without it.\"\"\"\n"),
    (C + 'rolling_native_loader.py', "**({'target_mask': True} if getattr(self.ds, 'target_mask', False) else {}))\n",
     "**({'target_mask': True} if getattr(self.ds, 'target_mask', False) else {}))\n        if (errors := getattr(self.ds, 'seen_command', None)) is not None:\n            req['seen'] = dict(attempt=str(attempt or ep['recording_sha256']), errors=asdict(errors))\n"),
    (C + 'rolling_native_loader.py', "from concurrent.futures import ThreadPoolExecutor\n", "from concurrent.futures import ThreadPoolExecutor\nfrom dataclasses import asdict\n"),
    (C + 'rolling_native_loader.py', "reshape(240, 320).astype(bool))\n",
     "reshape(240, 320).astype(bool))\n                if 'seen' in req:  # Every window has the same entries, or they would not form a batch.\n                    shown = data.get('goal_mask')\n                    sample['goal_mask'] = torch.from_numpy(np.unpackbits(np.frombuffer(shown, np.uint8)).reshape(240, 320).astype(bool)) if shown else torch.zeros(240, 320, dtype=torch.bool)\n                    sample['has_goal'] = torch.tensor(shown is not None)\n"),
    (C + 'rolling_native_loader.py', "self.bridge.submit(slot, token, i, pile, seed, chance if chance / 2 ** 64 < self.off_path else None)\n",
     "self.bridge.submit(slot, token, i, pile, seed, chance if chance / 2 ** 64 < self.off_path else None, f\"{self.q.epoch}:{k.split(':')[0]}\")\n"),
    ('src/so101/corrections.py', "self.snapshot.data[key][0], self.count & 0xffffffff)\n", "self.snapshot.data[key][0], self.count & 0xffffffff, attempt=f'{self.batches}:{self.windows.state_of.get(key, key.split(\":\")[0])}')  # Windows of one state are told the same.\n"),
    ('src/so101/corrections.py', "        self.pool, self.workers, self.count = pool, workers, 0\n", "        self.pool, self.workers, self.count, self.batches = pool, workers, 0, 0\n"),
    ('src/so101/corrections.py', "        found, waiting = {}, list(enumerate(keys))[::-1]\n", "        self.batches += 1\n        found, waiting = {}, list(enumerate(keys))[::-1]\n"),
    # Dataset.
    (C + 'simulation_dataset.py', "        box_sights=False,\n    ):\n", "        box_sights=False,\n        seen_command=None,\n    ):\n"),
    (C + 'simulation_dataset.py', "        if box_sights and not self.dense_live:\n",
     "        self.seen_command = seen_command  # ``seen_command.Errors``: the policy is told a direction and a box in the picture, with these errors.\n        if seen_command is not None and (box_sights or not self.dense_live):\n            raise ValueError('seen_command takes the place of box_sights and needs an SFT view')\n        if box_sights and not self.dense_live:\n"),
    (C + 'simulation_dataset.py', "        if self.dense_live:\n            # Current optical depth", "        seen = getattr(self, 'seen_command', None) is not None\n        if seen:\n            told, later, known = (np.asarray(rows[index][name], dtype=np.float32) for name in ('seen_now', 'seen_future', 'seen_known'))\n            current_box = np.zeros((self.max_entities, told.shape[-1]), dtype=np.float32)\n            current_box[:entity_count] = told[entity_order]\n            future_boxes = np.concatenate([pad(later[:, entity_order]), future_boxes[..., -1:]], -1)\n            future_known = pad(known[:, entity_order, None])[..., 0]\n            future_center_valid[:, :entity_count] = 1\n            current_visibility.fill(0)  # Whether something covers the piece is not told; no box is.\n        if self.dense_live:\n            # Current optical depth"),
    (C + 'simulation_dataset.py', "            \"future_visibility\": torch.from_numpy(future_boxes[..., -1]),\n", "            \"future_visibility\": torch.from_numpy(future_boxes[..., -1]),\n            **({'future_box_known': torch.from_numpy(future_known)} if seen else {}),\n"),
    # Live.
    (C + 'live_policy.py', "from so101.control_model.live_amodal import LiveAmodal\n", "from so101.control_model.live_amodal import LiveAmodal\nfrom so101.control_model.seen_command import JAW, SIZE, Belief, Errors\nfrom so101.control_model.seen_scene import SeenCommand, believe\n"),
    (C + 'live_policy.py', "        self._prepare_labels(source, episode, rows, index, index, False, False, 0.)\n",
     "        self._prepare_labels(source, episode, rows, index, index, False, False, 0.)\n        if self.seen is not None:\n            frame, roles = rows[index]['source_frame'], len(rows[index]['command_roles'])\n"
     "            told = SeenCommand(self.scene, self.amodal.middle, self.belief.closed).now(frame, self.belief, self.attempt, self.seen, self.noise_frame)\n"
     "            rows[index].update(seen_now=told, seen_future=np.zeros((HORIZON, roles, SIZE)), seen_known=np.zeros((HORIZON, roles)))  # A live window has nothing to predict.\n"),
    (C + 'live_policy.py', "    noise_frame = None  #", "    belief = attempt = None  # For a seen command: what the robot knows by now, and what the errors of this attempt follow from.\n    noise_frame = None  #"),
    (C + 'live_policy.py', "device='mps', seed=0, renderer=None, provider=None):\n        self.policy", "device='mps', seed=0, renderer=None, provider=None, errors=Errors()):\n        \"\"\"``errors``: how far what the policy is told is from the truth, for one that gets a seen command.\"\"\"\n        self.policy"),
    (C + 'live_policy.py', "episodes=[(name, episode, None)], samples=[(0, 0)])\n", "episodes=[(name, episode, None)], samples=[(0, 0)])\n        self.belief = None\n        if self.config.seen_command:\n            self.belief, self.target = Belief(float(self.limits[JAW, 0]), errors), command['target_index']\n            self.dataset.seen_command = errors\n            self.dataset.wrist_rgb_provider.__dict__.update(seen=errors, belief=self.belief, attempt=str(seed))\n"),
    (C + 'live_policy.py', "        states = encode_joints(joints, self.limits)\n", "        if self.belief is not None:\n            rig, jaw, told = wrist_rig(), np.asarray(joints)[:, JAW], np.asarray(previous_applied)[:, JAW]\n            believe(self.belief, np.asarray(body_poses)[:, self.target], np.asarray(arm_poses)[:, rig['link']], rig, jaw, np.where(np.isfinite(told), told, jaw))\n        states = encode_joints(joints, self.limits)\n"),
    (C + 'live_policy.py', "from so101.control_model.seen_scene import SeenCommand, believe\n", "from so101.control_model.seen_scene import SeenCommand, believe, wrist_rig\n"),
    (C + 'seen_scene.py', "def jaws_of(trajectory):", "@lru_cache(maxsize=1)\ndef wrist_rig():\n    \"\"\"How the wrist camera sits on its link, from the renderer's own profile, without a renderer.\"\"\"\n    return json.loads(np.load(Path(__file__).resolve().parents[1] / 'renderer_profiles/dense_arm_visual_v1.npz')['meta'].item())['camera']\n\n\ndef jaws_of(trajectory):"),
    (C + 'seen_scene.py', "import numpy as np\nfrom scipy", "from functools import lru_cache\nimport json\nfrom pathlib import Path\n\nimport numpy as np\nfrom scipy"),
    (C + 'seen_scene.py', "import IN_FRONT, JAW, LABEL_FRAMES, SPOT, Belief, Errors, between_jaws, camera_frame, command_numbers, middle_of, true_numbers", "import FOCAL, HEIGHT, IN_FRONT, IN_HAND, JAW, LABEL_FRAMES, SPOT, WIDTH, Belief, Errors, camera_frame, command_numbers, middle_of, true_numbers"),
    (C + 'seen_scene.py', " @ _in_hand())\n", " @ IN_HAND)\n"),
    (C + 'seen_scene.py', "def _in_hand():\n    from so101.control_model.seen_command import IN_HAND\n    return IN_HAND\n\n\n", ""),
    (C + 'seen_scene.py', "        from so101.control_model.seen_command import FOCAL, HEIGHT, WIDTH\n", ""),
    (C + 'seen_scene.py', "\n\n__all__ = ['SeenCommand', 'believe', 'between_jaws', 'jaws_of']\n", "\n"),
]
for name, old, new in E:
    path = R / name
    text = path.read_text()
    assert text.count(old) == 1, (name, text.count(old), old[:90])
    path.write_text(text.replace(old, new))
print(len(E), 'edits')
