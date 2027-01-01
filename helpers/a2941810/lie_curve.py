import json
import sys
for line in open('learn-lie.jsonl'):
    r = json.loads(line)
    if r['name'] == sys.argv[1]:
        print(r['step'], r['loss'], r['seconds'], *(f"{k}: follows {r[k]['follows']} slope {r[k]['slope']} right {r[k]['right']} |" for k in ('learned', 'unseen', 'validation')))
