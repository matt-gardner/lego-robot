"""Were these tries played with these weights? The log-probability of each decision, anew on the CPU from the state file, against the one stored while playing. usage: same_weights.py STATE.pt PLAYED.pt"""
import sys
import numpy as np
import torch
import nft_try as n
from so101.control_model.rl_update import Path as Drawn, current_log_probs
from so101.rollout_policy import BatchPolicy
loaded = n.load('grpo-2/weights-10')
state, z = (torch.load(f, map_location='cpu', weights_only=False, mmap=True) for f in sys.argv[1:3])
own = dict(loaded[0].named_parameters())
policy = BatchPolicy(loaded, 'cpu', sizes=(8,))
d = [z['groups'][g][0].decisions[i] for g, i in ((0, 1), (3, 2), (5, 4), (8, 1), (11, 3), (14, 2), (17, 1), (19, 1))]
for name in ('weights-10', 'learned', 'mean'):
    if name != 'weights-10':
        with torch.no_grad():
            for k, v in state[name].items():
                own[k].copy_(v)
    with torch.no_grad():
        now = current_log_probs(loaded[0].model._rl_velocity_function(policy.observation([x['sample'] for x in d])), Drawn(torch.stack([x['latents'] for x in d], 1), .3), torch.tensor([x['rows'] for x in d]))
    print(f"update {state['update']} {name}: apart from what was stored while playing {z['update']}, a decision:", np.round((now.sum(0) - torch.stack([x['probs'][:, :x['rows']].sum() for x in d])).abs().numpy(), 3).tolist(), flush=True)
