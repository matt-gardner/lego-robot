"""Decisions the trainer left out because their probability did not fit: was the play wrong or the comparison? Anew on the CPU. usage: left_out_check.py STATE-THAT-PLAYED.pt left-out-N.pt"""
import sys
import numpy as np, torch
import nft_try as n
from so101.control_model.rl_update import Path as Drawn, current_log_probs
from so101.rollout_policy import BatchPolicy
loaded = n.load('grpo-2/weights-10'); state = torch.load(sys.argv[1], map_location='cpu', weights_only=False, mmap=True)
own = dict(loaded[0].named_parameters())
with torch.no_grad():
    for k, v in state['learned'].items(): own[k].copy_(v)
policy, d = BatchPolicy(loaded, 'cpu', sizes=(8,)), torch.load(sys.argv[2], map_location='cpu', weights_only=False)
print(len(d), 'decisions', d[0].keys())
for low in range(0, len(d), 8):
    some = d[low:low + 8]; real = len(some); some = some + [some[-1]] * (8 - real)
    with torch.no_grad():
        now = current_log_probs(loaded[0].model._rl_velocity_function(policy.observation([x['sample'] for x in some])), Drawn(torch.stack([x['latents'] for x in some], 1), .3), torch.tensor([x['rows'] for x in some]))
    stored = torch.stack([x['probs'][:, :x['rows']].sum(1) for x in some], 1)
    apart = (now - stored).abs().amax(0)
    for x, a in list(zip(some, apart))[:real]:
        im = np.asarray(x['sample']['images'])
        print(x['attempt'], x['decision'], 'left out with', round(x['apart'], 2), '| on the CPU', round(float(a), 4), '| picture mean', round(float(im.mean()), 1), 'latents', round(float(x['latents'].abs().max()), 2))
