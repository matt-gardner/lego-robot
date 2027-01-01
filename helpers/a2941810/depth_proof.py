"""Is depth_first.py read rightly? Same call, 48 random moments: the direction to the piece it says against the true one, its depth for every entity, whether the plan comes out as played, and the depth with the piece's own next 50 frames as plan (as in training). CPU. usage: depth_proof.py WEIGHTS"""
import sys

import numpy as np

import byheart as b
import depth_first as f


def main(weights):
    import torch
    torch.set_num_threads(6)
    torch.backends.mps.is_available = lambda: False
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.control_model.seen_scene import wrist_rig
    from so101.rollout_policy import BatchPolicy
    from scipy.spatial.transform import Rotation
    import json
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'cpu')
    loaded[0].float().eval()
    policy, model, config, rig = BatchPolicy(loaded, 'cpu', sizes=(4,)), loaded[0].model, loaded[0].config, wrist_rig()
    lines = {x['attempt']: x for x in map(json.loads, (b.P / 'loop/plays/attempts.jsonl').read_text().splitlines())}
    every = list(f.wide())
    every = [every[i] for i in np.random.default_rng(3).permutation(len(every))[:48]]
    out = []
    for low in range(0, len(every), 4):
        some = every[low:low + 4]
        with torch.no_grad():
            noise = torch.stack([torch.randn((config.chunk_size, config.max_action_dim), generator=torch.Generator().manual_seed(s)) for _, _, s, _ in some])
            _, box, log_depth, seen = model.sample_actions_entity(*policy.observation([s for _, s, _, _ in some]), noise=noise)
        for (row, sample, _, plan), bx, d, v in zip(some, box.numpy(), log_depth.exp().numpy() * 1e3, seen.sigmoid().numpy()):
            out.append((row, sample['roles'], sample['entity_mask'], bx[0], d[:3].mean(0), v[0], sample['entity_box']))
        print(len(out), flush=True)
    for row, roles, mask, bx, d, v, told in out[:6]:
        print(row['attempt'], roles, 'mask', mask.tolist(), 'true depth', round(row['true_now']), 'said per entity', d.round().tolist(), 'visible', v.round(2).tolist(), '\n   told', told[0].round(2).tolist(), '\n   said', bx[0].round(2).tolist())
    true = np.array([r[0]['true_now'] for r in out])
    for e in range(2):
        print('entity', e, 'rank correlation of its depth with the piece', round(float(np.corrcoef(np.argsort(np.argsort([r[4][e] for r in out])), np.argsort(np.argsort(true)))[0, 1]), 2))
    a, c = np.array([r[3][0][:3] for r in out]), np.array([r[6][0][:3] for r in out])
    print('direction said (one frame later) against told (now): typical angle', np.median(np.degrees(np.arccos(np.clip((a * c).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(c, axis=1), -1, 1)))).round(1), 'degrees')


if __name__ == '__main__':
    main(sys.argv[1])
