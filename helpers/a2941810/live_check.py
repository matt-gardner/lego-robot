"""Is what the player did what the stored-picture path does? 50 decisions of a play, planned again from the kept inputs, in another process and in other company; the picture's answer by the trainer's path against the player's. Pipeline only. usage: live_check.py VALIDATION-FOLDER WEIGHTS      GPU, 30 s"""
import json, os, sys
from pathlib import Path
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import numpy as np, torch
import so101.train_entity_sim as trainer
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.control_model.simulation_dataset import TASK_PROMPTS
from so101.rollout_policy import BatchPolicy
from so101.trajectory_data import decode_actions, decode_joints, encode_joints, load_trajectory
W = Path(__file__).parent; folder = W / 'validation' / sys.argv[1]; ROOT = Path(os.environ['LEGO_ROOT'])
rows = [json.loads(l) for l in (folder / 'attempts.jsonl').read_text().splitlines()]; rng = np.random.default_rng(0); picked = []
loaded = load_entity_checkpoint(ROOT / 'outputs' / sys.argv[2], 'mps'); loaded[0].float().eval(); policy = BatchPolicy(loaded, sizes=(10,))
raw = torch.load(ROOT / 'outputs' / sys.argv[2] / 'model.pt', map_location='cpu', weights_only=True); own = loaded[0].state_dict()
print('weights in the file and in the player differ at most by', max(float((v.float() - own[k].cpu().float()).abs().max()) for k, v in raw.items()), 'over', len(raw), 'tensors | table of the past:', float(raw['model.history_time_embedding.weight'].abs().max()))
for r in [rows[i] for i in rng.permutation(len(rows))[:50]]:
    with np.load(folder / 'decisions' / f"{r['attempt']}.npz") as z:
        n = int(rng.integers(len(z['seed']))); s = {k: z[k][n] for k in ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}; c = len(s['entity_box'])
        s.update(actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(c, np.float32), entity_depth_valid=np.zeros(c, bool), entity_camera_position=np.zeros((c, 3), np.float32), task=TASK_PROMPTS[r['command']], roles=[str(x) for x in z['roles'][n]])
        name = [k for k in z.files if 'plan' in k][0]; picked.append((s, int(z['seed'][n]), z['applied_before_rad'][n], z[name][n], r['trajectory']))
off = []
for i in range(0, 50, 10):
    chunks, _ = policy.decide([p[0] for p in picked[i:i + 10]], [p[1] for p in picked[i:i + 10]])
    for (s, seed, applied, plan, trajectory), chunk in zip(picked[i:i + 10], chunks):
        limits = next(load_trajectory(b / trajectory).joint_limits for b in (ROOT / 'data/trajectories', Path(os.environ['LEGO_PLANNER']) / 'other-commands/EVALUATION-ONLY-test-29-piles/data/trajectories', Path(os.environ['LEGO_PLANNER']) / 'other-commands/EVALUATION-ONLY-test-29-piles/data') if (b / trajectory).exists())
        off.append(np.degrees(np.abs(decode_joints(decode_actions(chunk, encode_joints(applied, limits).astype(np.float32), loaded[2]), limits)[:len(plan)] - plan)).max())
print('plans again against the plans as played, largest difference of a plan in degrees: middle', np.median(off).round(4), 'most', np.max(off).round(4))
images = torch.from_numpy(np.stack([np.asarray(p[0]['images']) for p in picked])); prepared, _ = trainer.prepare_history_images(loaded[0], images.to('mps').float() / 255); real = loaded[0].model.vlm_with_expert.embed_image
with torch.no_grad():
    a = torch.cat([real(prepared[0][i:i + 10]) for i in range(0, 50, 10)]).float(); b = torch.cat([real(policy.observation([p[0] for p in picked[i:i + 10]])[0][0]) for i in range(0, 50, 10)]).float()
print('picture answers, trainer against player, largest relative difference', float((torch.linalg.vector_norm(a - b, dim=(1, 2)) / torch.linalg.vector_norm(b, dim=(1, 2))).max()), '| kept in 16 bit', float((torch.linalg.vector_norm(a.half().float() - b, dim=(1, 2)) / torch.linalg.vector_norm(b, dim=(1, 2))).max()))
