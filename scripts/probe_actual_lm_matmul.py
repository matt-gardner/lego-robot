"""Exactly TWO CPU operator replays, warnings-as-errors and scoped saved fenv.

No production operator/settings changes. Baseline operands must be published first.
"""
import argparse
import ctypes
import hashlib
from pathlib import Path
import platform
import subprocess
import sys
import traceback
import warnings
import numpy as np

from so101.actual_lm_appearance_audit import load,digest
from so101.cloud_checkpoint import atomic_json
from diagnose_actual_lm_numerics import encode

ROOT=Path(__file__).resolve().parents[1]
RECEIPT_SHA='57d121d26803fb51d1b9960ff5be311bbe4cf5af929c876224315eb5268066a7'


def decode(info):
    value=np.frombuffer(bytes.fromhex(info['raw_bytes_hex']),dtype=np.dtype(info['dtype_str'])).copy().reshape(info['shape'])
    if digest_bytes(value)!=info['raw_sha256'] or list(value.strides)!=info['strides']:raise ValueError('Operand dtype/shape/stride/byte reconstruction mismatch')
    return value


def digest_bytes(value):return hashlib.sha256(value.tobytes()).hexdigest()


def run(args):
    if digest(args.receipt)!=RECEIPT_SHA:raise ValueError('Published Mac operand receipt changed')
    source=ROOT/'scripts/numeric_fenv_probe.c'
    library=args.output/('fenv_probe.dylib' if sys.platform=='darwin' else 'fenv_probe.so')
    command=['/usr/bin/cc','-O0','-std=c11']+(['-dynamiclib'] if sys.platform=='darwin' else ['-shared','-fPIC'])+[str(source),'-o',str(library)]+([] if sys.platform=='darwin' else ['-lm'])
    compiled=subprocess.run(command,check=True,capture_output=True,text=True)
    lib=ctypes.CDLL(str(library))
    names=('flags','round','save_clear','restore','all','invalid','divzero','overflow','underflow','inexact')
    for name in names:
        function=getattr(lib,'probe_'+name);function.argtypes=[];function.restype=ctypes.c_int
    constants={name:getattr(lib,'probe_'+name)() for name in ('all','invalid','divzero','overflow','underflow','inexact')}
    receipt=load(args.receipt)
    center=receipt['center_projection_operands'];bbox=receipt['bbox_projection_operands']
    definitions=[('centerX_vector_matmul',decode(center['delta'])),
                 ('bbox_right_matrix_matmul',decode(bbox['subtracted_world_minus_camera']))]
    right=receipt['camera']['right']  # Original pinned operator uses this Python list.
    output=dict(schema='candidate002-two-matmul-fenv-probes-v1',scope='CPU diagnostic only; exactly2calls. No source/gate/tolerance/settings/library change; main-thread fenv restored.',
        receipt_reference=dict(path=str(args.receipt),sha256=RECEIPT_SHA),
        compiler_command=command,compiler_stdout=compiled.stdout,compiler_stderr=compiled.stderr,
        fenv_helper_sha256=digest(source),fenv_library_sha256=digest(library),fenv_flag_constants=constants,
        environment=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,numpy_path=np.__file__,
            numpy_error_policy=np.geterr(),numpy_config=np.show_config(mode='dicts')),
        hypotheses=dict(H1='Identical inputs/FK but operator reduction differs; falsified by differing prior raw intermediate or nonfinite logical operand/result.',
            H2='Warnings merely inherited main-thread flags; falsified when same operator warns after FE_ALL_EXCEPT clear. Does not identify worker flags/internal kernels or certify harmlessness.'),
        probes=[],operator_calls=0,Metal_renders=0,optimizer_updates=0,native_steps=0,tolerance_changed=False)
    for name,left in definitions:
        # Checks/encoding before save-clear cannot contaminate the controlled call.
        if not np.isfinite(left).all() or not np.isfinite(np.asarray(right)).all():raise ValueError('Nonfinite captured operands falsify harmless-roundoff hypothesis')
        description=dict(name=name,left=encode(left),right_original_python_list=right,
            all_logical_inputs_finite=True,left_abs_max=float(np.max(np.abs(left))),
            right_abs_max=float(np.max(np.abs(np.asarray(right)))),result=None,error=None)
        before=lib.probe_flags();round_before=lib.probe_round()
        if lib.probe_save_clear()!=0:raise RuntimeError('Cannot safely save/clear owned main-thread fenv')
        try:
            fresh=lib.probe_flags()
            if fresh!=0:raise RuntimeError('Fresh fenv flags are not zero')
            with warnings.catch_warnings():
                warnings.simplefilter('error',RuntimeWarning)
                try:
                    output['operator_calls']+=1
                    result=left @ right
                    flags_after=lib.probe_flags();round_after=lib.probe_round()
                except RuntimeWarning as error:
                    flags_after=lib.probe_flags();round_after=lib.probe_round()
                    description['error']=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
                    result=None
        finally:
            restored=lib.probe_restore();restored_flags=lib.probe_flags();restored_round=lib.probe_round()
        description.update(fenv_before_flags=before,fenv_fresh_flags=fresh,fenv_after_operator_flags=flags_after,
            rounding_before=round_before,rounding_after_operator=round_after,fenv_restore_returncode=restored,
            fenv_restored_flags=restored_flags,rounding_restored=restored_round)
        if restored!=0 or restored_round!=round_before or restored_flags!=before:raise RuntimeError('Owned fenv failed exact restoration')
        if result is not None:
            description['result']=encode(np.asarray(result))
            description['all_result_values_finite']=bool(np.isfinite(result).all())
        else:description['all_result_values_finite']='No returned value under warnings-as-errors; baseline outputs preserved in operand receipt'
        output['probes'].append(description)
        atomic_json(args.output/'operator_probes.json',output)
        print(name,description['error'] or description['result']['values'],
              'flags before/fresh/after/restored',before,fresh,flags_after,restored_flags)
    if output['operator_calls']!=2:raise AssertionError('Bounded operator call limit violated')
    output['status']='completed_diagnostic_not_proof'
    output['source_sha256']={name:digest(ROOT/name) for name in
        ('scripts/probe_actual_lm_matmul.py','scripts/diagnose_actual_lm_numerics.py','scripts/numeric_fenv_probe.c')}
    atomic_json(args.output/'operator_probes.json',output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.resolve()==ROOT/'outputs' or not args.output.resolve().is_relative_to(ROOT/'outputs'):raise ValueError('Use fresh own outputs subdirectory')
    args.output.mkdir(parents=True,exist_ok=False)
    run(args)
