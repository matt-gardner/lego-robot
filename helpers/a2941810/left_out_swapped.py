"""Were the plans of a left-out batch given to the wrong tries? First denoising step of every plan under every picture. usage: left_out_swapped.py STATE.pt left-out-N.pt"""
import sys
import numpy as np, torch
import nft_try as n
from so101.control_model.flow_rl import transition_distribution
from so101.control_model.rl_update import step_log_prob
from so101.rollout_policy import BatchPolicy
loaded = n.load('grpo-2/weights-10'); state = torch.load(sys.argv[1], map_location='cpu', weights_only=False, mmap=True)
own = dict(loaded[0].named_parameters())
with torch.no_grad():
    for k, v in state['learned'].items(): own[k].copy_(v)
policy, d = BatchPolicy(loaded, 'cpu', sizes=(8,)), torch.load(sys.argv[2], map_location='cpu', weights_only=False)
N = len(d); off = np.zeros((N, N)); x = torch.stack([e['latents'] for e in d], 1); stored = torch.stack([e['probs'] for e in d], 1)
print('the noise each began with is its own seed\'s:', [bool(torch.allclose(torch.randn((11, 50, 32), generator=torch.Generator().manual_seed(int(e['seed'])))[0], e['latents'][0], atol=1e-5)) for e in d])
with torch.no_grad():
    for i in range(N):
        v = loaded[0].model._rl_velocity_function(policy.observation([d[i]['sample']] * 8))
        for low in range(0, N, 8):
            js = [min(j, N - 1) for j in range(low, low + 8)]
            mean, std = transition_distribution(x[0][js], v(x[0][js], torch.ones(8)), 1., .1, .3)
            p = step_log_prob(x[1][js], mean, std, False)
            for a, j in enumerate(js): off[i, j] = float((p[a, :16] - stored[0, j, :16]).abs().sum())
print('own picture:', np.round(np.diag(off), 1).tolist()); print('best picture of each plan:', off.argmin(0).tolist()); print('how far with it:', np.round(off.min(0), 3).tolist())
