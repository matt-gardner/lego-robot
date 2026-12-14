"""Bounded CPU component validation only. Never invokes original matmul or FK."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys
import warnings

from so101.deterministic_r3 import load_r3_component,R3InputError,R3ResultError
from build_r3_bitcopy import build as build_bitcopy
from so101.cloud_checkpoint import atomic_json
from r3_validation_fixtures import fixtures,decimal_oracle,fraction_oracle,bits,SEED,RANDOM_CASES

ROOT=Path(__file__).resolve().parents[1]
SAVED_SHA='57d121d26803fb51d1b9960ff5be311bbe4cf5af929c876224315eb5268066a7'
PARENT_SHA='e0e7070e4560f2b2ec3e5d736d77842d16ed76a9e409eb65856c7f9a7a23a69e'


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(),parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def oracle_outcome(a,b):
    results=[]
    for oracle in (decimal_oracle,fraction_oracle):
        try:results.append(dict(result_bits=bits(oracle(a,b))))
        except OverflowError:results.append(dict(error='R3ResultError'))
    if results[0]!=results[1]:raise AssertionError('Independent oracles disagree')
    return results[0]


def build_fenv(output):
    source=ROOT/'scripts/numeric_fenv_probe.c'
    library=output/('r3_fenv.dylib' if sys.platform=='darwin' else 'r3_fenv.so')
    argv=['/usr/bin/cc','-O0','-std=c11']+(['-dynamiclib'] if sys.platform=='darwin' else ['-shared','-fPIC'])+[str(source),'-o',str(library)]+([] if sys.platform=='darwin' else ['-lm'])
    compile_result=subprocess.run(argv,check=True,capture_output=True,text=True)
    lib=ctypes.CDLL(str(library))
    for name in ('flags','round','save_clear','restore','all','invalid','divzero','overflow','underflow','inexact'):
        function=getattr(lib,'probe_'+name);function.argtypes=[];function.restype=ctypes.c_int
    return lib,dict(compiler_argv=argv,compiler_stdout=compile_result.stdout,compiler_stderr=compile_result.stderr,
        source_sha256=digest(source),library_sha256=digest(library),
        flag_constants={name:getattr(lib,'probe_'+name)() for name in ('all','invalid','divzero','overflow','underflow','inexact')})


def invalid_cases():
    class FloatAlias(float):pass
    class ListAlias(list):pass
    snan=struct.unpack('>d',bytes.fromhex('7ff0000000000001'))[0]
    return [('int_entry',[1,0.,0.]),('bool_entry',[True,0.,0.]),('short_vector',[1.,0.]),
        ('long_vector',[1.,0.,0.,0.]),('nested_vector',[[1.],[0.],[0.]]),
        ('positive_inf',[float('inf'),0.,0.]),('negative_inf',[-float('inf'),0.,0.]),
        ('quiet_nan',[float('nan'),0.,0.]),('signaling_nan',[snan,0.,0.]),
        ('float_alias',[FloatAlias(1.),0.,0.]),('list_alias',ListAlias([1.,0.,0.])),
        ('generator',(x for x in [1.,0.,0.]))]


def call_scoped(lib,component,a,b):
    before=lib.probe_flags();round_before=lib.probe_round()
    if lib.probe_save_clear()!=0:raise RuntimeError('Cannot safely save/clear owned fenv')
    result=None;error=None
    try:
        fresh=lib.probe_flags()
        if fresh!=0:raise RuntimeError('Fenv not clear')
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            try:result=component(a,b)
            except Exception as value:error=value
        after=lib.probe_flags();round_after=lib.probe_round()
    finally:
        restored=lib.probe_restore();restored_flags=lib.probe_flags();restored_round=lib.probe_round()
    if restored!=0 or restored_flags!=before or restored_round!=round_before:
        raise RuntimeError('Owned fenv was not restored exactly')
    outcome=dict(error=type(error).__name__) if error is not None else dict(result_bits=bits(result))
    return outcome,dict(before_flags=before,fresh_flags=fresh,after_component_flags=after,
        before_rounding=round_before,after_component_rounding=round_after,
        restore_returncode=restored,restored_flags=restored_flags,restored_rounding=restored_round,
        warning_or_unexpected_error=None if error is None or type(error) in (R3InputError,R3ResultError) else
            dict(type=type(error).__name__,message=str(error))),error


def run(args):
    if digest(args.saved_operands)!=SAVED_SHA or digest(args.parent_reference)!=PARENT_SHA:
        raise ValueError('Saved immutable reference changed')
    protected={
        'outputs/rust-demonstrations-v1/actual-lm-wrist-candidate-v1/revision-002/candidate.json':'f6cbac3dc9b2283bf60d6bec2ef6ffa5047cfddaaa18741f29ace528c6c40c18',
        'outputs/rust-demonstrations-v1/actual-lm-wrist-candidate-v1/revision-002/manifest.json':'bd187ce07d8beba4472215bb03c1b35427d9554cda2d18a20072a1644f3caa79',
        'outputs/rust-demonstrations-v1/actual-lm-scope-inventory-v1/revision-001/inventory.json':'41f660e62614f9824d860d58ce1c1b6bf70378c8cc30ca61c57c7e1c67b18c27',
        'outputs/actual-lm-Mac-live-preflight-v3/preflight.json':'0f8a35a21ca0794083bfa9fde849f9eb027f9b3345850ba213325a0841a3a731',
        'outputs/actual-lm-Mac-operator-probes-v1/operator_probes.json':'7cd95ba112c6a6b0ebf5e92165c0ef725cead9e2df45d5e9e53e1597c425d983',
        'outputs/actual-lm-portable-identity-v1/portable_identity_proof.json':'3a89a944097ea25cd2170c84cd31471efa9fdbde75bce7c0fa070c3c06d0446d'}
    for relative,h in protected.items():
        if digest(args.data_root/relative)!=h:raise ValueError('Protected original artifact changed: '+relative)
    protected_sources={str(ROOT/'src/so101/pathtrace_recordings.py'):digest(ROOT/'src/so101/pathtrace_recordings.py')}
    saved=load(args.saved_operands);parent=load(args.parent_reference)
    a=saved['center_projection_operands']['delta']['values'];b=saved['camera']['right']
    expected_bits=bits(parent['exact_real_dot_correctly_rounded_float64'])
    population=fixtures()+[dict(name='saved_original_ordinal0_centerX',a=a,b=b,expected=expected_bits)]
    if len(population)!=97:raise AssertionError('Fixed population changed')
    helper,helper_receipt=build_bitcopy(args.output/'owned_bitcopy_helper')
    component=load_r3_component(helper,helper_receipt)
    lib,fenv=build_fenv(args.output)
    report=dict(schema='opt-in-exact-R3-component-CPU-validation-v1',status='starting',
        component='so101.deterministic_r3.load_r3_component(...)(a,b)',
        owned_bitcopy_helper=component.helper_provenance,named_cases=32,seeded_cases=RANDOM_CASES,private_seed=SEED,
        saved_original_operand_cases=1,valid_domain_fixture_count=97,rows=[],invalid_rows=[],
        saved_operand_reference=dict(path=str(args.saved_operands),sha256=SAVED_SHA),
        parent_rational_reference=dict(path=str(args.parent_reference),sha256=PARENT_SHA),
        saved_expected_correctly_rounded_bits=expected_bits,fenv_diagnostic=fenv,
        protected_original_artifact_sha256=protected,protected_existing_source_sha256=protected_sources,
        environment=dict(python=sys.version,platform=platform.platform(),machine=platform.machine()),
        independent_oracles='Decimal5000 significant digits with Inexact/Rounded traps; Fraction exact rational conversion. Neither shares integer bit-rounding implementation.',
        producer_integrated=False,canonical_operand_substitution=False,independent_local_FK_policy_unchanged=True,
        old_strict_gate_still_false=True,appearance_proof_blocked=True,
        original_matmul_probes=0,Metal_renders=0,optimizer_updates=0,native_steps=0,normalization_fit=False)
    report_path=args.output/'R3_validation.json'
    all_pass=True
    for case in population:
        expected=oracle_outcome(case['a'],case['b'])
        known=case['expected']
        if known=='overflow' and expected!={'error':'R3ResultError'}:raise AssertionError('Literal overflow fixture disagrees')
        if known not in (None,'overflow') and expected!={'result_bits':known}:raise AssertionError('Literal boundary bits disagree')
        observed,flags,error=call_scoped(lib,component,case['a'],case['b'])
        passed=observed==expected and flags['after_component_flags']==0 and flags['before_rounding']==flags['after_component_rounding']
        all_pass &= passed
        report['rows'].append(dict(name=case['name'],a_hex=[v.hex() for v in case['a']],b_hex=[v.hex() for v in case['b']],
            independent_oracle_outcome=expected,component_outcome=observed,fenv=flags,passed=passed))
        atomic_json(report_path,report)
    for name,value in invalid_cases():
        observed,flags,error=call_scoped(lib,component,value,[1.,1.,1.])
        passed=observed=={'error':'R3InputError'} and flags['after_component_flags']==0
        all_pass &= passed
        report['invalid_rows'].append(dict(name=name,component_outcome=observed,fenv=flags,passed=passed))
        atomic_json(report_path,report)
    for relative,h in protected.items():
        if digest(args.data_root/relative)!=h:raise ValueError('Protected original artifact mutated: '+relative)
    for path,h in protected_sources.items():
        if digest(path)!=h:raise ValueError('Existing renderer source mutated')
    report.update(status='component_validation_passed' if all_pass else 'component_validation_failed',
        all_fixed_results_bitexact_to_both_oracles=all(r['component_outcome']==r['independent_oracle_outcome'] for r in report['rows']),
        unexpected_warning_or_error_count=sum(r['fenv']['warning_or_unexpected_error'] is not None for r in report['rows']+report['invalid_rows']),
        nonzero_component_fenv_count=sum(r['fenv']['after_component_flags']!=0 for r in report['rows']+report['invalid_rows']),
        original_hashes_unchanged=digest(args.saved_operands)==SAVED_SHA and digest(args.parent_reference)==PARENT_SHA,
        source_sha256={relative:digest(ROOT/relative) for relative in ('src/so101/deterministic_r3.py',
            'src/so101/_r3_bitcopy.c','scripts/build_r3_bitcopy.py',
            'scripts/r3_validation_fixtures.py','scripts/validate_deterministic_r3.py','scripts/numeric_fenv_probe.c')},
        scope='CPU opt-in component only, not a whole-chain fix or producer change. Ordinal10/upstream differences and backend warning root remain blockers; no proof/training readiness claim.')
    atomic_json(report_path,report)
    print(report['status'],len(report['rows']),'valid-domain fixtures',len(report['invalid_rows']),'invalid fixtures',
          'nonzero_fenv',report['nonzero_component_fenv_count'],'unexpected_warning_error',report['unexpected_warning_or_error_count'])
    if not all_pass:raise SystemExit(2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--saved-operands',type=Path,required=True);p.add_argument('--parent-reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    args=p.parse_args()
    if args.output.resolve()==ROOT/'outputs' or not args.output.resolve().is_relative_to(ROOT/'outputs'):raise ValueError('Fresh own output directory required')
    args.output.mkdir(parents=True,exist_ok=False)
    run(args)
