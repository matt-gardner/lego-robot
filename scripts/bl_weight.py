"""Fetch BrickLink catalog weight per part id (g). Usage: bl_weight.py OUT.json ID [ID...]
Tries the id as given, then without a trailing letter suffix (3068b -> 3068). Records the URL used."""
import json, re, subprocess, sys, time

def fetch(pid):
    url = f"https://www.bricklink.com/v2/catalog/catalogitem.page?P={pid}"
    html = subprocess.run(["curl", "-s", "-m", "20", "-A", "Mozilla/5.0", url],
                          capture_output=True, text=True).stdout
    m = re.search(r'id="item-weight-info">([0-9.]+)g<', html)
    return (float(m.group(1)), url) if m else (None, url)

out = {}
for pid in sys.argv[2:]:
    for cand in dict.fromkeys([pid, re.sub(r'[a-z]+\d*$', '', pid)]):
        w, url = fetch(cand)
        time.sleep(1.5)
        if w is not None:
            out[pid] = {"bricklink_id": cand, "weight_g": w, "url": url}
            break
    else:
        out[pid] = None
    print(pid, out[pid], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
