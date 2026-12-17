"""Convert a list of part ids with batch_general.one into OUT/rows.jsonl (2 workers).
Usage: convert_ids.py OUT_DIR IDS_FILE"""
import json, sys, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import batch_general as B

if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    ids = open(sys.argv[2]).read().split()
    c = collections.Counter()
    with open(out/'rows.jsonl', 'w') as fh, ProcessPoolExecutor(2, initializer=B.init, initargs=(str(out),)) as ex:
        futs = [ex.submit(B.one, {'part_id': i}, 'rect') for i in ids]
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:
                r = {'part_id': '?', 'status': 'error', 'error': repr(e)}
            fh.write(json.dumps(r, default=float)+'\n'); fh.flush()
            c[(r['status'], r.get('body_method'))] += 1
    for k, v in c.most_common():
        print(v, k)
