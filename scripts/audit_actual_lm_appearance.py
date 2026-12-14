"""Read-only Mac CPU gate for immutable actual-LM candidate002, no training or render."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
from so101.actual_lm_appearance_audit import audit
from so101.cloud_checkpoint import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.resolve()==ROOT/'outputs' or not args.output.resolve().is_relative_to(ROOT/'outputs'):
        raise ValueError('Use fresh own-checkout outputs subdirectory')
    args.output.mkdir(parents=True,exist_ok=False)
    path=args.output/'audit.json'
    try:
        with patch.object(mj,'mj_step',side_effect=AssertionError('MuJoCo dynamics forbidden')):
            result=audit(args.manifest,args.data_root,ROOT,args.output)
        atomic_json(path,result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('actual_compiled_fields',)},indent=2))
        if not result['compiled_identity']['passed']:raise SystemExit(2)
    except Exception as error:
        atomic_json(path,dict(status='error',error=f'{type(error).__name__}: {error}',
            native_steps=0,optimizer_updates=0,Metal_renders=0,dependent_proof_started=False))
        raise


if __name__=='__main__':main()
