"""The mean of several saved states. usage: mean_of.py OUT.pt SAVED.pt ..."""
import sys

import torch

states = [torch.load(f, map_location='cpu', weights_only=True) for f in sys.argv[2:]]
torch.save({k: torch.stack([s[k].float() for s in states]).mean(0) for k in states[0]}, sys.argv[1])
print(sys.argv[1], 'mean of', len(states))
