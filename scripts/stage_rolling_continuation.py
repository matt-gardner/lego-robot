"""Prepare a NEW managed output after verified predecessor death. No process launch."""
import argparse, json, os, shutil, subprocess
from pathlib import Path
from so101.control_model.dense_tape import read,write,sha
from so101.control_model.rolling_native_admission import admit

def main():
    p=argparse.ArgumentParser();p.add_argument('parent',type=Path);p.add_argument('dest',type=Path);p.add_argument('--revision',required=True);a=p.parse_args();src=a.parent;dst=a.dest;status=read(src/'sync_status.json');assert status['state']!='running';ps=subprocess.check_output(['ps','-axo','command='],text=True).splitlines();assert not any(' -m so101.train_entity_sim ' in line for line in ps),'live optimizer'
    store=src.parent/'resident-rolling-v1';root=store/'revisions'/a.revision;admit(root);receipt=read(src/'checkpoint_receipt.json');blob=src/'verified_dense_states'/(receipt['training_state_sha256']+'.pt');assert receipt['retained']['current']==dict(sha256=sha(blob),step=receipt['step']);dst.mkdir();out=dst/'training';out.mkdir();os.link(blob,out/'training_state.pt');os.link(blob,dst/'parent-training-state.pt');write(dst/'parent-receipt.json',receipt)
    journal=src/'pre-switch-journal/sparse-pass-ids';journal=journal if journal.is_dir() else src/'legacy-journal';shutil.copytree(journal,dst/'legacy-journal');hist=src/'training/validation_history.json'
    if hist.is_file():write(out/'validation_history.json',[h for h in read(hist) if h['step']<=receipt['step']]);
    manifest=src/'training/validation_set.json'
    if manifest.is_file():shutil.copyfile(manifest,out/'validation_set.json')
    c=read(src/'prepared.json');repo=Path(__file__).resolve().parents[1];c['cwd']=str(repo);c['env']['PYTHONPATH']=str(repo/'src');c['log_root']=str(out);argv=c['argv'];
    for arg,v in {'--output':out,'--training-state':out/'training_state.pt','--collection':root,'--validation-split':root/'split.json','--dense-live-qualification':root/'receipt.json'}.items():argv[argv.index(arg)+1]=str(v)
    write(dst/'prepared.json',c);print(dst,receipt['step'],receipt['training_state_sha256'])
if __name__=='__main__':main()
