#!/bin/bash
# After the method test (nft_big.py show has printed its last line): how far the plans of grpo-2's own weights after 25 rounds are from those of weights-10, on the same held-back states. usage: real25.sh
cd "$(dirname "$0")"; . ./env.sh; export PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." DEVICE=cpu
until grep -q "^grpo: plans moved" nft-big.log; do sleep 20; done
nice -n 19 $PY -W ignore - <<'E'
import os
from pathlib import Path
import torch
O = Path(os.environ['LEGO_ROOT']) / 'outputs'
s = torch.load(O / 'grpo-2/state-25.pt', map_location='cpu', weights_only=False)
torch.save({k: v for k, v in s['learned'].items() if 'mask_head' not in k}, O / 'grpo-2-keep/real25.pt')
E
nice -n 19 $PY -W ignore nft_big.py ask real25
$PY - <<'E'
import json
import numpy as np
a, c = (json.load(open(f'nft-big-{k}.json'))['plans'] for k in ('start', 'real25'))
far = np.array([[np.linalg.norm(np.subtract(x[i], y[i])) for i in (0, 1)] for x, y in zip(a, c)])
print(f'REAL grpo-2, 15 rounds from weights-10 to 25: plans moved {far[:, 0].mean():.2f} mm at 0.5 s, {far[:, 1].mean():.2f} mm at 1.7 s, {len(far)} states')
E
