"""The last moments of turn_data.py --three --two, one line each. usage: three_last.py MINUTES NAME [NAME ...]"""
import glob
import json
import os
import sys
import time

for name in sys.argv[2:]:
    print(name)
    for path in sorted(glob.glob(f'/mnt/data/lego-planner-takeover/work/turn-three/{name}/states/*.json'), key=os.path.getmtime):
        if time.time() - os.path.getmtime(path) < 60 * float(sys.argv[1]):
            job = json.load(open(path))
            if job['seconds'] > 4:
                print(job['name'][:9], round(job['seconds']), [(row.get('wanted') and round(row['wanted']), row.get('rolls_deg'), row.get('turns_deg'), row['result'][:38], row.get('trace', '')[-200:]) for row in job['rows']])
