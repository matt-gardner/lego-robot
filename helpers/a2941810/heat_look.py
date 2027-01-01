"""One line on heat per half minute, for a watched start. usage: heat_look.py LOG [EVERY-S]"""
import json
import sys

rows, every = [json.loads(line) for line in open(sys.argv[1]) if '"max_c"' in line], float(sys.argv[2]) if len(sys.argv) > 2 else 30
last = 0
for row in rows:
    if row['t'] - last >= every or row is rows[-1]:
        last = row['t']
        print(f"{(row['t'] - rows[0]['t']) / 60:5.1f} min  {row['max_c']:5.1f} C  fans {'/'.join(str(f['rpm']) for f in row['fans'])}")
print('hottest', max(r['max_c'] for r in rows), 'fastest fan', max(f['rpm'] for r in rows for f in r['fans']))
