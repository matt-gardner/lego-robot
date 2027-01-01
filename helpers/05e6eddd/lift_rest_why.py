"""lift_rest_why.py FILE ATTEMPT...   For replayed plays without a lift: how the piece was carried while a finger was on it and it stood 10 mm and more over its lowest place before."""
import json
import sys

import numpy as np

for line in open(sys.argv[1]):
    r = json.loads(line)
    if 'trace' not in r or r['attempt'] not in sys.argv[2:]:
        continue
    low, high, seen = 1e9, [], []
    for tick, z, lay, links, share, lift in r['trace']:
        low = min(low, z)
        if links and z - low >= .01:
            high.append((tick * .002, round((z - low) * 1e3), links, share, None if lay is None else round((z - lay) * 1e3, 1)))
    share = np.array([h[3] for h in high]) if high else np.zeros(0)
    over = np.array([h[4] for h in high if h[4] is not None])
    print(r['attempt'], 'frames touched and high', len(high), '| carried by others >10 %:', int((share > .1).sum()), 'median share', round(float(np.median(share)), 2) if len(share) else None, '| in the air', int((share <= .1).sum()), 'of these over last rest mm',
          [h[4] for h in high if h[3] <= .1][:12], '| fingers', sorted({l for h in high for l in h[2]}), '| example', high[len(high) // 2] if high else None)
