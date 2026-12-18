"""Prepare (do not launch) a fresh named local monitor directory and bounded argv."""
import argparse
import json
from pathlib import Path
import sys

p=argparse.ArgumentParser(); p.add_argument('data',type=Path); p.add_argument('run'); p.add_argument('--steps',type=int,default=10); p.add_argument('--validation',default='E-held000-1720-place'); a=p.parse_args()
if Path(a.run).name!=a.run or not a.run.startswith('native-dense-photo-pilot-'): p.error('invalid run name')
repo=Path(__file__).resolve().parents[1]; data=a.data.resolve(); monitor=data/'outputs'/a.run; monitor.mkdir(exist_ok=False); logs=monitor/'evidence'; logs.mkdir(); env={'PYTHONPATH':str(repo/'src'),'PYTHONDONTWRITEBYTECODE':'1','PYTORCH_ENABLE_MPS_FALLBACK':'0','SO101_LDRAW_SOURCE':str(data/'lego-canonical/pieces/source'),'HF_HOME':str(data/'hf'),'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
prepared={'argv':[sys.executable,'scripts/native_dense_photo_pilot.py',str(data),str(logs),'--steps',str(a.steps),'--validation',a.validation],'cwd':str(repo),'env':env,'max_seconds':1800,'log_root':str(logs)}
(monitor/'prepared.json').write_text(json.dumps(prepared,indent=2)); print(monitor/'prepared.json')
