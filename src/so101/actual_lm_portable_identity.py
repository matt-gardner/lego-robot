"""NEW absent-plugin representation proof, never a correction of the strict gate."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import math

from so101.actual_lm_appearance_audit import (MANIFEST_SHA,CANDIDATE_SHA,INVENTORY_SHA,canonical)

SCHEMA='actual-lm-absent-plugin-c-char-portable-identity-v1'
EMPTY_SHA=hashlib.sha256(b'').hexdigest()
EXPECTED_FIELDS_SHA='9b308f54284614600104e43800b12987fe65450e752107abea8d109289571443'
DECLARATIONS={
    'mjmodel.h':'af8bbffd810da5af097c2da5d9baefdf79b75b24b10f6bf0ba147ef8331e3e4e',
    'mjxmacro.h':'f5bde770caf11a082b4d9fdb3aeb6bf230172daf96e73ae4a87fde0ceb2f8588',
    'structs.py':'d80d620feaf7cba053b33cbe0fe129fe8e6a736f8e554383758b9eef13406219'}
SOURCE_PINS=dict(manifest=MANIFEST_SHA,candidate=CANDIDATE_SHA,inventory=INVENTORY_SHA,
    xml='ba990625c2c5149ed2d5b1442ba2fd3076af8f8854f6a487ff9608d96db6b964',
    producer='18e37fe2cd9011a97c6a6e2b4d19859ec3a38388aa753ed897ca7013488d3a7c',
    scope='e0b7ba34aa4fdf3d193d100de000ba2a78798536577e1f9d9597b290d845a4ce',
    renderer='e21b5da17e249fd3dd55b223fecbe257f48b22d39b3a605a18ac44ca1f6f6af8',
    profile='0ec54982c6b94be11281a283018bac9394e27fc7ad070aefb263cd4d0f0fcc79',
    renderer_dependency='94827a57b9293a587bd9663e0b1b4bb84caa1e6d8dae171ac4d442d4486a8d48')


def typed_equal(a,b):
    if type(a) is not type(b):return False
    if type(a) is dict:
        return a.keys()==b.keys() and all(typed_equal(a[k],b[k]) for k in a)
    if type(a) is list:return len(a)==len(b) and all(typed_equal(x,y) for x,y in zip(a,b))
    return a==b


def require(condition,reason):
    if not condition:raise ValueError(reason)


def require_json_tree(value,ancestors=None):
    """Canonical JSON hashing must not erase tuple/subclass/type differences."""
    kind=type(value)
    if kind in (str,int,bool,type(None)):return
    if kind is float:
        require(math.isfinite(value),'Nonfinite JSON scalar refused');return
    require(kind in (dict,list),'Only exact built-in JSON types allowed')
    ancestors=set() if ancestors is None else ancestors
    identity=id(value)
    require(identity not in ancestors,'Cyclic object is not a JSON tree')
    ancestors.add(identity)
    try:
        if kind is dict:
            require(all(type(k) is str for k in value),'JSON object keys must be literal strings')
            children=value.values()
        else:children=value
        for child in children:require_json_tree(child,ancestors)
    finally:ancestors.remove(identity)


def absent_population(value):
    require(type(value) is dict and value.keys()=={'nplugin','npluginattr'},'Exact plugin population fields required')
    require(all(type(v) is int and v==0 for v in value.values()),'Populated or mistyped plugin population refused')


def descriptor(value):
    require(type(value) is dict and value.keys()=={'dtype','shape','sha256'},'Exact plugin_attr descriptor keys required')
    require(type(value['dtype']) is str and value['dtype'] in ('int8','uint8'),'Only literal int8/uint8 C-char dtype allowed')
    require(type(value['shape']) is list and len(value['shape'])==1 and type(value['shape'][0]) is int and value['shape'][0]==0,'Only shape [integer 0] allowed')
    require(type(value['sha256']) is str and value['sha256']==EMPTY_SHA,'Only exact empty bytes allowed')


def representation(value,declared):
    keys={'array_type','dtype','dtype_str','dtype_char','dtype_kind','shape','strides',
          'itemsize','elements','nbytes','C_contiguous','F_contiguous','bytes_sha256'}
    require(type(value) is dict and value.keys()==keys,'Exact live array metadata fields required')
    descriptor(dict(dtype=value['dtype'],shape=value['shape'],sha256=value['bytes_sha256']))
    require(value['array_type']=='numpy.ndarray' and type(value['array_type']) is str,'Only actual ndarray representation allowed')
    require(typed_equal(value['dtype'],declared['dtype']) and typed_equal(value['shape'],declared['shape']) and value['bytes_sha256']==declared['sha256'],'Live representation disagrees with its original descriptor')
    code={'int8':('|i1','b','i'),'uint8':('|u1','B','u')}[value['dtype']]
    require(tuple(value[k] for k in ('dtype_str','dtype_char','dtype_kind'))==code,'Inconsistent C-char dtype metadata')
    require(all(type(value[k]) is str for k in ('dtype_str','dtype_char','dtype_kind')),'Dtype metadata types changed')
    require(type(value['strides']) is list and len(value['strides'])==1 and type(value['strides'][0]) is int and value['strides'][0]==0,'Exact measured zero-element stride required')
    require(all(type(value[k]) is int and value[k]==target for k,target in
                [('itemsize',1),('elements',0),('nbytes',0)]),'Only exact one-byte empty array allowed')
    require(value['C_contiguous'] is True and value['F_contiguous'] is True,'Contiguity metadata changed')


def compare(expected,actual,linux_live,mac_live,linux_population,mac_population,
            linux_declarations,mac_declarations,source_pins):
    """Strictly scoped immutable-reference proof. Does not mutate/coerce inputs."""
    for value in (expected,actual,linux_live,mac_live,linux_population,mac_population,
                  linux_declarations,mac_declarations,source_pins):require_json_tree(value)
    require(typed_equal(source_pins,SOURCE_PINS),'Immutable source/camera/material/renderer contract changed')
    require(type(expected) is dict and hashlib.sha256(canonical(expected).encode()).hexdigest()==EXPECTED_FIELDS_SHA,
            'Immutable original compiled reference changed')
    require(type(actual) is dict and len(expected)==len(actual)==587 and expected.keys()==actual.keys(),
            'Missing/extra/changed compiled field population')
    require(all(type(k) is str for k in actual),'Compiled field-name type changed')
    for name in expected:
        if name!='plugin_attr':require(typed_equal(expected[name],actual[name]),'Non-exempt compiled field changed: '+name)
    require(typed_equal(linux_declarations,DECLARATIONS) and typed_equal(mac_declarations,DECLARATIONS),
            'Trusted C-char declaration/introspection provenance changed')
    absent_population(linux_population);absent_population(mac_population)
    for fields,population in ((expected,linux_population),(actual,mac_population)):
        require(all(type(fields[k]) is int and fields[k]==0 and fields[k]==population[k]
                    for k in ('nplugin','npluginattr')),'Model plugin population changed')
        descriptor(fields['plugin_attr'])
    representation(linux_live,expected['plugin_attr']);representation(mac_live,actual['plugin_attr'])
    strict=all(typed_equal(expected[k],actual[k]) for k in expected)
    # This first wrapper proof is explicitly for the observed original mismatch,
    # not a relabelled pass of the producer's strict typed gate.
    require(strict is False,'This version is scoped to the preserved strict dtype mismatch')
    return dict(schema=SCHEMA,portable_representation_gate=True,strict_typed_gate=False,
        original_typed_mismatch=deepcopy(dict(field='plugin_attr',expected=expected['plugin_attr'],actual=actual['plugin_attr'])),
        exception=dict(field='plugin_attr',scope='Absent-plugin C-char signedness representation only',
            expected_live=deepcopy(linux_live),actual_live=deepcopy(mac_live),
            linux_population=deepcopy(linux_population),mac_population=deepcopy(mac_population),
            declaration_sha256=deepcopy(DECLARATIONS),all_other_fields_exact=586,
            byte_values_changed=False,dtype_coercion_performed=False,blanket_empty_array_exemption=False),
        immutable_source_pins=deepcopy(SOURCE_PINS),original_expected_fields_sha256=EXPECTED_FIELDS_SHA,
        benchmark_only=True,admitted=False,training_ready=False,validation_candidate_rows=0,
        dependent_Metal_authorized=False,Metal_renders=0,optimizer_updates=0,native_steps=0,
        scope='NEW portable representation wrapper only; does not rewrite candidate/manifest/fingerprints or pass original strict gate. Parent validation/routing still required before any sensor/Metal proof.')
