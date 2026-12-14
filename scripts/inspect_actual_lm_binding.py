"""CPU-only receipt for a blocked candidate gate; never waives it or renders."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np
from so101.actual_lm_appearance_audit import (load,digest,local_path,verify_reference,
    compiled_fields,exact_identity_gate,CANDIDATE_SHA)
from so101.cloud_checkpoint import atomic_json

ROOT=Path(__file__).resolve().parents[1]


def array_metadata(value):
    return dict(dtype=str(value.dtype),dtype_str=value.dtype.str,dtype_char=value.dtype.char,
        dtype_kind=value.dtype.kind,shape=list(value.shape),strides=list(value.strides),
        itemsize=value.itemsize,elements=value.size,nbytes=value.nbytes,
        C_contiguous=bool(value.flags.c_contiguous),F_contiguous=bool(value.flags.f_contiguous),
        bytes_sha256=hashlib.sha256(value.tobytes()).hexdigest())


def run(args):
    gate=load(args.audit/'audit.json')
    if gate['status']!='blocked_compiled_identity' or gate['dependent_Metal_proof_started'] is not False:
        raise ValueError('This receipt only inspects an already blocked immutable gate')
    candidate=args.candidate
    if digest(candidate)!=CANDIDATE_SHA:raise ValueError('Candidate source changed')
    c=load(candidate);seen={}
    xml=local_path(c['source_scene']['xml_path'],args.data_root)
    if digest(xml)!=c['source_scene']['xml_sha256']:raise ValueError('Source XML changed')
    assets={}
    for info in c['assets']:
        path=verify_reference(info,args.data_root,None,seen)
        key=Path(info['path']).name
        raw=path.read_bytes()
        if key in assets and assets[key]!=raw:raise ValueError('VFS asset ambiguity')
        assets[key]=raw
    with patch.object(mj,'mj_step',side_effect=AssertionError('MuJoCo dynamics forbidden')):
        model=mj.MjModel.from_xml_string(xml.read_text(),assets=assets)
    actual=compiled_fields(model);expected=c['identity_visible_proof']['all_compiled_fields']
    if actual!=gate['actual_compiled_fields']:raise ValueError('CPU recompile differs from first blocked gate')
    report=[]
    for name in sorted(expected.keys()|actual.keys()):
        row=dict(field=name,exact=expected.get(name)==actual.get(name),
                 expected_descriptor=expected.get(name),actual_descriptor=actual.get(name))
        value=getattr(model,name,None)
        if isinstance(value,np.ndarray):row['actual_live_array']=array_metadata(value)
        report.append(row)
    atomic_json(args.output/'all_587_field_comparison.json',dict(fields=report,
        exact=sum(r['exact'] for r in report),different=sum(not r['exact'] for r in report),
        gate_waived=False,Metal_proof_started=False))
    package=Path(mj.__file__).parent
    definitions=[]
    for relative,needle in [('include/mujoco/mjmodel.h','char*     plugin_attr;'),
                            ('include/mujoco/mjxmacro.h','( char,    plugin_attr,'),
                            ('introspect/structs.py',"name='plugin_attr'")]:
        path=package/relative
        lines=path.read_text().splitlines()
        hits=[i for i,line in enumerate(lines) if needle in line]
        if len(hits)!=1:raise ValueError('Expected unique installed binding declaration')
        i=hits[0];start=max(0,i-2);end=min(len(lines),i+9 if relative.endswith('.py') else i+3)
        definitions.append(dict(path=str(path),sha256=digest(path),start_line=start+1,end_line=end,
                                excerpt='\n'.join(lines[start:end])))
    binaries={str(path):digest(path) for pattern in ('_structs*.so','libmujoco*.dylib') for path in package.glob(pattern)}
    producer=args.audit/'pinned_producer_source/src/so101/teacher_wrist_candidate.py'
    text=producer.read_text().splitlines();i=next(i for i,s in enumerate(text) if s.startswith('def compiled_fields('))
    receipt=dict(status='blocked_no_waiver',scope='Read-only live binding metadata; no render, dynamics, optimizer or source edits',
        Python=sys.version,python_compiler=platform.python_compiler(),machine=platform.machine(),platform=platform.platform(),
        numpy_version=np.__version__,numpy_path=np.__file__,mujoco_version=mj.__version__,mujoco_path=mj.__file__,
        binding_binary_sha256=binaries,installed_declarations=definitions,
        producer_descriptor_source=dict(path=str(producer),sha256=digest(producer),start_line=i+1,
            excerpt='\n'.join(text[i:i+15]),meaning='Producer uses str(value.dtype), value.shape and raw bytes directly, with no explicit signedness conversion'),
        expected_declared_descriptor=expected['plugin_attr'],actual_live_plugin_attr=array_metadata(model.plugin_attr),
        expected_original_strides='Not serialized by original producer; request original Linux live receipt, do not synthesize from np.empty/NPZ',
        expected_dtype_derived_itemsize=np.dtype(expected['plugin_attr']['dtype']).itemsize,
        nplugin=int(model.nplugin),npluginattr=int(model.npluginattr),
        Python_property_doc=getattr(type(model),'plugin_attr').__doc__,
        exact_gate=exact_identity_gate(expected,actual),
        ULP_interpretation='plugin_attr has zero integer elements: no numeric difference or ULP distance exists; dtype mismatch still blocks the exact typed-field contract',
        audit_source_sha256={str(Path(__file__).resolve().relative_to(ROOT)):digest(__file__),
            'src/so101/actual_lm_appearance_audit.py':digest(ROOT/'src/so101/actual_lm_appearance_audit.py')},
        dependent_Metal_proof_started=False,gate_waived=False,normalization_fit=False,native_steps=0,optimizer_updates=0)
    atomic_json(args.output/'binding_receipt.json',receipt)
    for path,h in seen.items():
        if digest(path)!=h:raise ValueError('Original asset changed during metadata inspection')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('exact_gate',)},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if not args.output.resolve().is_relative_to(ROOT/'outputs') or args.output.resolve()==ROOT/'outputs':raise ValueError('Use fresh own outputs subdirectory')
    args.output.mkdir(parents=True,exist_ok=False)
    run(args)
