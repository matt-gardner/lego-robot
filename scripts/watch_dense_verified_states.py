"""CPU publisher for an already managed local dense run; never starts or restarts training."""
import argparse,json,time
from pathlib import Path
from publish_entity_checkpoint_receipt import publish


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();run=a.run;checkpoint=run/'training/training_state.pt';last=None;began=time.monotonic()
    while True:
        status=json.loads((run/'sync_status.json').read_text());log=run/'training/sft_training.json';trained=log.exists() and bool(json.loads(log.read_text()).get('steps'))
        if checkpoint.is_file():
            st=checkpoint.stat();sig=st.st_ino,st.st_size,st.st_mtime_ns
            parent=run/'parent-receipt.json'
            if parent.exists() and not (run/'checkpoint_receipt.json').exists():
                receipt=json.loads(parent.read_text());prior=run/'parent-training-state.pt'
                if prior.is_file() and checkpoint.samefile(prior):last=sig
            if not trained:last=sig
            elif sig!=last:
                try: receipt=publish(run)
                except RuntimeError as err:
                    if 'during verification' not in str(err) and 'while pinning' not in str(err):raise
                except ValueError as err:
                    if 'Not a completed MPS training state' not in str(err):raise
                else: print('published',receipt['step'],receipt['training_state_sha256'],flush=True);last=sig
        if status['state']!='running' or time.monotonic()-began>3650:break
        time.sleep(2)
if __name__=='__main__':main()
