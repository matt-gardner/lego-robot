import json,os,re
from pathlib import Path
line=next(l for l in open('validate.py') if l.strip().startswith('listed = [row for row')).strip()
def run(f,**e):
    for k in('TEST_KINDS','COMMANDS','FIRST_ROWS'): os.environ.pop(k,None)
    os.environ.update(e,STARTS=f); s={}; exec(line,dict(json=json,Path=Path,os=os),s); return len(s['listed'])
T=os.environ['LEGO_PLANNER']+'/other-commands/EVALUATION-ONLY-test-29-piles/TEST.json'
print('dagger-5 now',run('ready-dagger-5.json'),'of',len(json.load(open('ready-dagger-5.json')))); print('test 29',run(T,COMMANDS='grasp',TEST_KINDS='whole beside'),'all',run(T))
