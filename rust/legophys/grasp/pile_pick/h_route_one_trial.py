"""One exclusive, no-retry, non-quota Rust diagnosis. Uses the original scene/target (no base search)."""
import json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
import legophys
from h_route_same_target_report import PIN,SOURCE,sha,report

HERE=Path(__file__).resolve().parent
OUT=SOURCE.parents[3]/'h-route-repair-validation-v1'/'Hprep-place-control-1950'
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2)

def main():
    m=json.loads((SOURCE.parent/'manifest.json').read_text());assert sha(SOURCE)==PIN==m['recording_sha256']
    with np.load(SOURCE,allow_pickle=False) as z:r=json.loads(str(z['result']))
    assert r['part']=='3003p13' and r['target']==34 and not r['picked'];assert sha(Path(legophys._native.__file__))==m['native_sha256'] and sha(Path(r['robot_file']))==m['robot_sha256'];pile=Path(m['pile']);assert sha(pile/'pile.json')==m['pile_sha256'] and sha(pile/'world.snapshot')==m['snapshot_sha256']
    # Start with a minimal environment, then restore both manifest and the recorder's effective settings.
    env={k:os.environ[k] for k in ('PATH','HOME','LD_LIBRARY_PATH','LANG') if k in os.environ};env.update(m['env']);env.update({k:v for k,v in r['env'].items() if v is not None});env.update(m['rigid_transform']);env.update(H_PLACE_ONLY='1',H_ROUTE_CONTACT_READBACK='1',R_TARGET='.215',GOAL=m['goal_xy']);assert env['TARGET']=='34' and env['GRASP_ONLY']=='1' and not env.get('HEADING_IDX')
    assert shutil.disk_usage(SOURCE.parent).free>45*2**30 and OUT.parent.parent.name=='outputs'; OUT.mkdir(parents=True,exist_ok=False)
    write(OUT/'trial.json',dict(source=str(SOURCE),source_sha256=PIN,quota_credit=False,retries=0,target=34,part=r['part'],native_sha256=m['native_sha256'],robot_sha256=m['robot_sha256'],pile_sha256=m['pile_sha256'],snapshot_sha256=m['snapshot_sha256'],env=env,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip()))
    with (OUT/'generation.log').open('x') as log:
        try: rc=subprocess.run([sys.executable,'-u',str(HERE/'dense_run.py'),str(OUT/'episode.npz')],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1850).returncode
        except subprocess.TimeoutExpired:rc=124
    if rc!=0 or not (OUT/'episode.npz').is_file(): result=dict(generation_rc=rc,recorded=False,quota_credit=False)
    else:result=report(OUT/'episode.npz')
    write(OUT/'comparison.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
