"""CPU preflight of authorized candidate002 live Metal appearance/sensor audit."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import mujoco as mj
from so101.actual_lm_live_appearance import preflight
from so101.actual_lm_appearance_audit import digest
from so101.cloud_checkpoint import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--portable-proof',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cpu-only',action='store_true')
    args=p.parse_args()
    if args.output.resolve()==ROOT/'outputs' or not args.output.resolve().is_relative_to(ROOT/'outputs'):raise ValueError('Use fresh own outputs subdirectory')
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        if not args.cpu_only:raise ValueError('Only CPU preflight implemented; no implicit renderer launch')
        with patch.object(mj,'mj_step',side_effect=AssertionError('MuJoCo dynamics forbidden')):
            value=preflight(args.manifest,args.portable_proof,args.data_root,ROOT,args.output)
        value['audit_source_sha256']={name:digest(ROOT/name) for name in
            ('scripts/audit_actual_lm_live_appearance.py','src/so101/actual_lm_live_appearance.py',
             'src/so101/actual_lm_portable_identity.py','src/so101/actual_lm_appearance_audit.py')}
        atomic_json(args.output/'preflight.json',value)
        print(json.dumps({k:v for k,v in value.items() if k not in ('future_renderer','dependency_pins')},indent=2))
        if value.get('preflight_passed') is not True:raise SystemExit(2)
    except Exception as error:
        atomic_json(args.output/'error.json',dict(status='CPU_preflight_error',error=f'{type(error).__name__}: {error}',
            Metal_renders=0,optimizer_updates=0,native_steps=0,dependent_proof_started=False))
        raise


if __name__=='__main__':main()
