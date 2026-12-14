"""CPU-only NEW portable wrapper proof. Never changes the original strict gate."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch
import mujoco as mj
import numpy as np

from so101.actual_lm_appearance_audit import (audit,load,digest,local_path,MANIFEST_SHA,CANDIDATE_SHA,INVENTORY_SHA)
from so101.actual_lm_portable_identity import compare,typed_equal,require
from so101.cloud_checkpoint import atomic_json

ROOT=Path(__file__).resolve().parents[1]
STRICT_SHA='06d4e9a61651442f5c4e48651f5b3c18a2e1f79650d516e4b00753b27614870d'
MAC_SHA='dcf1b735fbad44f8ee9b77d69a8d770342f68261e4da8936f049e1e098388553'
LINUX_SHA='45590c191f58bb970ae989ad0e56cffd0818cc2cf24d5c9036c3e0a68497d199'


def reference(path):return dict(path=str(path),sha256=digest(path))


def normalize_receipt_keys(value,linux=False,array_type=None):
    """New wrapper's key spelling only; no dtype/value/shape coercion."""
    return dict(array_type=value['type'] if linux else array_type,
        dtype=value['dtype'],dtype_str=value['dtype_str'],dtype_char=value['dtype_char'],dtype_kind=value['dtype_kind'],
        shape=value['shape'],strides=value['strides'],itemsize=value['itemsize'],
        elements=value['size' if linux else 'elements'],nbytes=value['nbytes'],
        C_contiguous=value['c_contiguous' if linux else 'C_contiguous'],
        F_contiguous=value['f_contiguous' if linux else 'F_contiguous'],
        bytes_sha256=value['raw_sha256' if linux else 'bytes_sha256'])


def run(args):
    for path,sha in ((args.manifest,MANIFEST_SHA),(args.strict_audit,STRICT_SHA),
                     (args.mac_receipt,MAC_SHA),(args.linux_receipt,LINUX_SHA)):
        require(digest(path)==sha,'Immutable contract/receipt changed: '+str(path))
    manifest=load(args.manifest)
    candidate_path=local_path(manifest['candidate']['path'],args.data_root)
    require(digest(candidate_path)==CANDIDATE_SHA,'Candidate changed')
    candidate=load(candidate_path)
    inventory=local_path(candidate['inventory']['path'],args.data_root)
    require(digest(inventory)==INVENTORY_SHA,'Inventory changed')
    strict=load(args.strict_audit);mac=load(args.mac_receipt);linux=load(args.linux_receipt)
    require(strict['compiled_identity']['passed'] is False,'Original strict gate must remain false')
    # Recompile/reverify all source refs without source edits or any rendering.
    work=args.output/'strict_recheck';work.mkdir()
    with patch.object(mj,'mj_step',side_effect=AssertionError('MuJoCo dynamics forbidden')):
        rechecked=audit(args.manifest,args.data_root,ROOT,work)
    require(typed_equal(rechecked,strict),'Original strict result or current source cohort changed')
    atomic_json(work/'audit.json',rechecked)
    z=np.load(work/'Mac_compiled_arrays.npz',allow_pickle=False)
    require(len(z.files)==482,'Compiled ndarray population changed')
    for name in z.files:
        value=z[name];info=rechecked['actual_compiled_fields'][name]
        require(str(value.dtype)==info['dtype'] and list(value.shape)==info['shape'] and
                hashlib.sha256(value.tobytes()).hexdigest()==info['sha256'],'Mac array/descriptor changed: '+name)
    plugin=z['plugin_attr']
    live=mac['actual_live_plugin_attr']
    current=dict(dtype=str(plugin.dtype),dtype_str=plugin.dtype.str,dtype_char=plugin.dtype.char,
        dtype_kind=plugin.dtype.kind,shape=list(plugin.shape),strides=list(plugin.strides),
        itemsize=plugin.itemsize,elements=plugin.size,nbytes=plugin.nbytes,
        C_contiguous=bool(plugin.flags.c_contiguous),F_contiguous=bool(plugin.flags.f_contiguous),
        bytes_sha256=hashlib.sha256(plugin.tobytes()).hexdigest())
    require(typed_equal(current,live),'Current zero-array representation differs from pinned live receipt')
    require(type(plugin) is np.ndarray,'Compiled plugin array container changed')
    mac_declarations={}
    for info in mac['installed_declarations']:
        require(digest(info['path'])==info['sha256'],'Installed Mac declaration changed')
        mac_declarations[Path(info['path']).name]=info['sha256']
    for path,sha in mac['binding_binary_sha256'].items():require(digest(path)==sha,'Installed Mac binding binary changed')
    provenance=linux['source_provenance']
    linux_declarations={Path(provenance[k]['path']).name:provenance[k]['sha256'] for k in
        ('installed_mjmodel_header','installed_mjxmacro_header','installed_binding_introspection')}
    require(typed_equal({Path(k).name:v for k,v in linux['input_pins'].items()},
        {'manifest.json':MANIFEST_SHA,'candidate.json':CANDIDATE_SHA,
         'identity-visible-model.xml':candidate['source_scene']['xml_sha256']}),'Linux receipt source pins changed')
    require(typed_equal(linux['serialized_original_descriptor'],candidate['identity_visible_proof']['all_compiled_fields']['plugin_attr']),
            'Linux serialization/actual candidate descriptor changed')
    source_xml=local_path(candidate['source_scene']['xml_path'],args.data_root)
    producer=work/'pinned_producer_source/src/so101'
    source_pins=dict(manifest=digest(args.manifest),candidate=digest(candidate_path),inventory=digest(inventory),
        xml=digest(source_xml),producer=digest(producer/'teacher_wrist_candidate.py'),scope=digest(producer/'teacher_scope_inventory.py'),
        renderer=digest(ROOT/'src/so101/pathtrace_recordings.py'),
        profile=digest(ROOT/'src/so101/renderer_profiles/pile_pathtrace_v1.json'),
        renderer_dependency=digest(ROOT/'src/so101/pathtrace_pile.py'))
    proof=compare(candidate['identity_visible_proof']['all_compiled_fields'],rechecked['actual_compiled_fields'],
        normalize_receipt_keys(linux['actual_array'],linux=True),
        normalize_receipt_keys(live,array_type=type(plugin).__module__+'.'+type(plugin).__name__),
        linux['model_population'],{'nplugin':mac['nplugin'],'npluginattr':mac['npluginattr']},
        linux_declarations,mac_declarations,source_pins)
    proof.update(original_strict_gate_reference=reference(args.strict_audit),
        immutable_manifest_reference=reference(args.manifest),immutable_candidate_reference=reference(candidate_path),
        immutable_inventory_reference=reference(inventory),Linux_live_receipt_reference=reference(args.linux_receipt),
        Mac_live_receipt_reference=reference(args.mac_receipt),fresh_strict_recheck_reference=reference(work/'audit.json'),
        fresh_compiled_arrays_reference=reference(work/'Mac_compiled_arrays.npz'),
        reverified_original_reference_count=rechecked['read_only_original_reference_count'],
        all_482_array_descriptors_reverified=True,normalization_fit=False,
        audit_source_sha256={relative:digest(ROOT/relative) for relative in
          ('scripts/prove_actual_lm_portable_identity.py','src/so101/actual_lm_portable_identity.py',
           'src/so101/actual_lm_appearance_audit.py')})
    for path,sha in ((args.manifest,MANIFEST_SHA),(candidate_path,CANDIDATE_SHA),(inventory,INVENTORY_SHA),
                     (args.strict_audit,STRICT_SHA),(args.mac_receipt,MAC_SHA),(args.linux_receipt,LINUX_SHA)):
        require(digest(path)==sha,'Immutable input changed during wrapper proof')
    atomic_json(args.output/'portable_identity_proof.json',proof)
    print('Portable representation wrapper PASS; original strict typed gate FALSE; no Metal/optimizer/dynamics/normalization, parent validation required.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','strict-audit','mac-receipt','linux-receipt','data-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    require(args.output.resolve()!=ROOT/'outputs' and args.output.resolve().is_relative_to(ROOT/'outputs'),'Use fresh own outputs subdirectory')
    args.output.mkdir(parents=True,exist_ok=False)
    try:run(args)
    except Exception as error:
        atomic_json(args.output/'proof_error.json',dict(schema='actual-lm-absent-plugin-c-char-portable-identity-v1',
            portable_representation_gate=False,strict_typed_gate=False,error=f'{type(error).__name__}: {error}',
            dependent_Metal_authorized=False,Metal_renders=0,optimizer_updates=0,native_steps=0))
        raise
