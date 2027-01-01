"""For a trial of mask_part.py before windows with real pixels exist: the filled box the model is told, less a corner, as the mask. NEVER for a real run. usage: fake_masks.py IN.pt OUT.pt"""
import sys

import numpy as np
import torch

rows = torch.load(sys.argv[1], weights_only=False)
print(rows[0]['sample']['entity_box'][0])
for x in rows:
    box, mask = np.asarray(x['sample']['entity_box'][list(x['sample']['roles']).index('object')]), np.zeros((240, 320), bool)
    if box[7]:
        a, b, c, d = np.array([(box[3] - box[5] / 2) * 320, (box[4] - box[6] / 2) * 240, (box[3] + box[5] / 2) * 320, (box[4] + box[6] / 2) * 240]).round().astype(int)
        mask[b:d, a:c] = True
        mask[b:b + (d - b) // 3, a:a + (c - a) // 2] = False
    x['masks'] = dict(target_mask=np.packbits(mask))
print(np.mean([np.unpackbits(x['masks']['target_mask']).sum() for x in rows]))
torch.save(rows, sys.argv[2])
