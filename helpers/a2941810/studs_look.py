"""Contact sheet: standing hands with many visible studs, by distance, as the encoder gets the picture (1.6 times, cut round the piece); crosses = where studs.py says a stud or tube is visible (right copy only). usage: studs_look.py OUT.png"""
import pickle
import sys

import numpy as np
from PIL import Image, ImageDraw

import probe_far as f

rows, s = pickle.loads(f.STATES.read_bytes()), np.load(f.OUT / 'studs.npy')
rng, sheet = np.random.default_rng(5), Image.new('RGB', (6 * 260, 4 * 270))
k = 0
for low, high in ((60, 75), (75, 85), (85, 97), (97, 140)):
    own = [i for i, r in enumerate(rows) if low <= r['depth'] < high and s[i, 0] + s[i, 1] >= 4 and (r['kind'] == 'standing' or high > 97)]
    for i in rng.choice(own, 6, replace=False):
        r = rows[i]
        pic = Image.fromarray(np.moveaxis(np.asarray(r['sample']['images'])[-1], 0, -1).astype(np.uint8)).resize((512, 384), Image.BILINEAR)
        x, y = (r['points'].mean(0) * 1.6).clip([125, 120], [512 - 125, 384 - 120])
        cut = pic.crop((int(x - 125), int(y - 120), int(x + 125), int(y + 120)))
        sheet.paste(cut, (k % 6 * 260, k // 6 * 270 + 18))
        ImageDraw.Draw(sheet).text((k % 6 * 260 + 2, k // 6 * 270 + 3), f"{r['depth']:.0f} mm, {r['kind'][:5]}, studs {s[i, 0]:.0f} tubes {s[i, 1]:.0f}, grid {s[i, 4] * 1.6:.0f} px", fill='white')
        k += 1
sheet.save(sys.argv[1])
