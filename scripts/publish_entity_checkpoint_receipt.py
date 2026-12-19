"""Publish the last verified checkpoint step without coupling web reads to torch.load."""
import argparse
import json
import os
from pathlib import Path
import torch
from so101.cloud_checkpoint import atomic_json


def publish(run):
    path=run/'training/training_state.pt'
    with path.open('rb') as f:
        ident=os.fstat(f.fileno()); state=torch.load(f,map_location='cpu',weights_only=False)
        n=state['step']; assert type(n) is int and n>0 and state['model'] and state['rng']['backend']=='mps'; slots=state['optimizer']['state']; assert slots and all(v['step'].item()==n for v in slots.values()); assert state['log']['steps'][-1]['step']==n
        if not os.path.samestat(ident,path.stat()): raise RuntimeError('Checkpoint replaced during verification; no receipt published')
        dst=run/'checkpoint_receipt.json'
        if dst.exists() and json.loads(dst.read_text())['step']>n:raise RuntimeError('Refusing to rewind receipt')
        atomic_json(dst,{'step':n});print(f'verified step={n}, Adam states={len(slots)}, bytes={ident.st_size}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);publish(p.parse_args().run)
