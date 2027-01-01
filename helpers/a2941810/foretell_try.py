"""Does foretell.Extra give a gradient, and only from direction and depth?"""
import time
import torch
import byheart as b
import foretell
import rl_sft
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
if __name__ == '__main__':
    torch.mps.set_per_process_memory_fraction(14e9 / torch.mps.recommended_max_memory())
    policy, config, norm = load_entity_checkpoint(b.ROOT / 'outputs/loop-1-fork-390/weights-921-mean', 'mps')
    policy.float().eval()
    policy.model.box_to_base = .78
    policy.model.rl_train_full_model = True
    e = foretell.Extra(False)
    for _ in range(2):
        t = time.time()
        found = e.loss(rl_sft.trainer, policy, config)
        torch.mps.synchronize()
        print({k: round(float(v), 4) for k, v in found.items()}, round(time.time() - t, 1), 's')
    size = lambda word: sum(float(p.grad.norm()) ** 2 for k, p in policy.named_parameters() if word in k and p.grad is not None) ** .5
    print({w: round(size(w), 3) for w in ('tracking_head', 'action_out_proj', 'lm_expert', 'vision_model')}, torch.mps.driver_allocated_memory() / 1e9)
