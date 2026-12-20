"""One writer for a running native job: stage, independently admit, then atomically switch CURRENT. No optimizer launch."""
import argparse,fcntl,json,tempfile,time,traceback
from pathlib import Path
from refresh_resident_catalog import refresh
from so101.control_model.dense_tape import read,write
from so101.control_model.rolling_native_admission import admit
from so101.control_model.rolling_resident import require


def poll(store,run,*,legacy=False,stage_only=False):
    with (store/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);before=read(store/'CURRENT.json');old=read(store/'revisions'/before['revision']/'collection.json')
        with tempfile.TemporaryDirectory(dir=store) as tmp:
            stage=Path(tmp);(stage/'objects').symlink_to(store/'objects');(stage/'revisions').symlink_to(store/'revisions');write(stage/'CURRENT.json',before);refresh(store.parent,stage,store,store.parent,native_ordinary_only=not legacy);pin=read(stage/'CURRENT.json')
        root=store/'revisions'/pin['revision'];new=read(root/'collection.json');changed=old!=new
        if changed:
            admit(root);require(set(old['train_segments'])<=set(new['train_segments']) and all(new['simulated_amodal_segments'][k]==v for k,v in old['simulated_amodal_segments'].items()) and all(new['recordings'][k]==v for k,v in old['recordings'].items()),'refusing non-additive arrival revision')
            if not stage_only:write(store/'CURRENT.json',pin)
        if stage_only:write(run/'qualified-candidate.json',pin);print('qualified, not published:',pin,flush=True);return
        status=dict(time=time.time(),previous=before,observed=pin,published=pin if changed else before,changed=changed,summary=read(root/'summary.json'));write(run/'intake-status.json',status);print(json.dumps(status),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--seconds',type=int,default=120);p.add_argument('--legacy',action='store_true');p.add_argument('--stage-only',action='store_true');a=p.parse_args();store=a.run.parent/'resident-rolling-v1'
    if a.stage_only:poll(store,a.run,legacy=a.legacy,stage_only=True);return
    while read(a.run/'sync_status.json')['state']=='running':
        try:poll(store,a.run,legacy=a.legacy)
        except Exception as e:write(a.run/'intake-status.json',dict(time=time.time(),error=str(e),traceback=traceback.format_exc()));traceback.print_exc()
        time.sleep(a.seconds)
if __name__=='__main__':main()
