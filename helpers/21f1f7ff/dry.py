"""The loop worker's whole answer to failed plays of a folder, into scratch. usage: dry.py PLAYS_FOLDER WORK"""
import json,sys,types,time
from pathlib import Path
import loop_worker as W
plays,work=map(Path,sys.argv[1:]); loop=work/'loop'; loop.mkdir(parents=True,exist_ok=True)
if not (loop/'plays').exists(): (loop/'plays').symlink_to(plays)
W.begin(); args=types.SimpleNamespace(loop=loop,work=work)
for line in map(json.loads,open(plays/'attempts.jsonl')):
    print(line['attempt'],{k:line.get(k) for k in ('success','command','pile','target','round','from_rl','start','recordings','engine_sha256','played_at','motion','states','kind')})
    t=time.time(); _,_,rows,_=W.job((args,'look',line)); print('look',round(time.time()-t,1),str(rows)[:900])
    if not isinstance(rows,dict): continue
    for row in rows['first']+rows['more']:
        t=time.time(); _,_,[r],_=W.job((args,'ask',(line,row))); print(' ',row[0],row[1],'|',r['result'],r.get('begun_from'),(r.get('audit') or {}).get('named'),round(time.time()-t,1),(r.get('trace') or '')[-300:])
