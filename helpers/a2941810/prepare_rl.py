"""Prepared launch of an RL run. usage: [LEGO_ROOT=PATH] prepare_rl.py NAME WEIGHTS_RUN TRAIN_SERVER|control:SECONDS EVAL_SERVER [extra trainer arguments]. Writes OUTPUT/prepared.json for sync_gpu_dashboard.py --local.
LEGO_ROOT is the folder that holds data, outputs, hf and lego-canonical."""
import json, os, sys
from pathlib import Path
D = Path(os.environ['LEGO_ROOT']); R = '/Users/matt/lego-robot-episodes'; E = D/'data/collection-logs/episode-tests'
name, run, train, ev, *more = sys.argv[1:]; O = D/'outputs'/name; O.mkdir(exist_ok=True)
if (O/'prepared.json').exists(): raise SystemExit(f'{O} is already prepared')
own = ['--server', str(E/train)] if not train.startswith('control:') else ['--control', train.split(':')[1]]
argv = ['/Users/matt/lego-robot/.venv/bin/python', '-W', 'ignore', 'scripts/train_rl.py', str(D/'data'), str(D/'outputs'/f'original-entity-sft-256-{run}'/'training'), str(O/'training'), *own, '--eval-server', str(E/ev), *more]
env = dict(PYTHONPATH=f'{R}/src', HF_HOME=str(D/'hf'), HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', PYTORCH_ENABLE_MPS_FALLBACK='0', SO101_LDRAW_SOURCE=str(D/'data/catalog/source'), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
(O/'prepared.json').write_text(json.dumps(dict(argv=argv, cwd=R, env=env, max_seconds=None, log_root=str(O/'training')), indent=1)); print(O/'prepared.json')
