"""Read exact new-build prefix artifacts: float bits, map contents AND order.

Never deserializes a World, steps physics, changes a snapshot or injects state.
The map-keyed VIEW is solely a sidecar comparison, never a native input.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

LABELS=('O','A1','B1','A2','B2')
PAIRS=(('O','A1'),('O','B1'),('A1','B1'),('A1','A2'),('B1','B2'))


def read(p):return json.loads(p.read_text())
def blob(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def sha(data):return hashlib.sha256(data).hexdigest()
def emit(path,v):
    with path.open('x') as out:json.dump(v,out,indent=2);out.write('\n')
def equal(a,b):
    if isinstance(a,float) and isinstance(b,float):return struct.pack('>d',a)==struct.pack('>d',b)
    return type(a) is type(b) and a==b


def map_keyed_view(v):
    if isinstance(v,dict):
        if v.get('kind')=='map':
            entries=[[map_keyed_view(k),map_keyed_view(x)] for k,x in v['values']]
            entries.sort(key=lambda e:blob(e[0]))
            return {k:(entries if k=='values' else map_keyed_view(x)) for k,x in v.items()}
        return {k:map_keyed_view(x) for k,x in v.items()}
    if isinstance(v,list):return [map_keyed_view(x) for x in v]
    return v


def compare(a,b):
    differences=[];maps=[];duplicates=[]
    def diff(path,x,y,kind='value_or_bit_difference'):
        differences.append(dict(path=path,kind=kind,left=x,right=y))
    def walk(x,y,path):
        if type(x) is not type(y):diff(path,x,y,'node_type_difference');return
        if isinstance(x,dict):
            if x.get('kind')=='map' and y.get('kind')=='map':
                walk(x['meta'],y['meta'],path+'.map_meta')
                xkeys=[blob(k).decode() for k,_ in x['values']];ykeys=[blob(k).decode() for k,_ in y['values']]
                xd={blob(k).decode():(k,v) for k,v in x['values']};yd={blob(k).decode():(k,v) for k,v in y['values']}
                duplicate=len(xd)!=len(xkeys) or len(yd)!=len(ykeys)
                if duplicate:duplicates.append(dict(path=path,left_key_order=xkeys,right_key_order=ykeys))
                start=len(differences)
                for key in sorted(set(xd)|set(yd)):
                    p=path+'{typed_key='+key+'}'
                    if key not in xd:diff(p,None,yd[key],'added_key_and_content')
                    elif key not in yd:diff(p,xd[key],None,'missing_key_and_content')
                    else:walk(xd[key][1],yd[key][1],p)
                maps.append(dict(path=path,left_entries=len(xkeys),right_entries=len(ykeys),
                    duplicate_serialized_keys=duplicate,key_sets_equal=set(xd)==set(yd),
                    actual_iteration_order_equal=xkeys==ykeys,keyed_contents_equal=len(differences)==start and not duplicate,
                    left_actual_key_order=xkeys,right_actual_key_order=ykeys,
                    left_ordered_sha256=sha(blob(x)),right_ordered_sha256=sha(blob(y)),
                    left_map_keyed_view_sha256=sha(blob(map_keyed_view(x))),
                    right_map_keyed_view_sha256=sha(blob(map_keyed_view(y)))))
                return
            if x.get('kind') in ('struct','struct_variant') and x.get('kind')==y.get('kind'):
                walk(x['meta'],y['meta'],path+'.struct_meta')
                xx=x['values'];yy=y['values']
                if len(xx)!=len(yy):diff(path+'.field_count',len(xx),len(yy))
                for i,(left,right) in enumerate(zip(xx,yy)):
                    if left[0]!=right[0]:diff(path+f'.field_order[{i}]',left[0],right[0])
                    walk(left[1],right[1],path+'.'+left[0])
                return
            if x.keys()!=y.keys():diff(path+'.object_keys',list(x),list(y))
            for k in sorted(x.keys()&y.keys()):walk(x[k],y[k],path+'.'+k)
        elif isinstance(x,list):
            if len(x)!=len(y):diff(path+'.length',len(x),len(y))
            for i,(left,right) in enumerate(zip(x,y)):walk(left,right,path+f'[{i}]')
        elif not equal(x,y):diff(path,x,y)
    walk(a,b,'$')
    return dict(ordered_equal=a==b,map_keyed_value_bits_equal=not differences and not duplicates,
                differences=differences,maps=maps,duplicate_key_ambiguities=duplicates)


def inventory(v):
    counts=Counter()
    def walk(x):
        if isinstance(x,dict):
            if 'kind' in x:counts[x['kind']]+=1
            for child in x.values():walk(child)
        elif isinstance(x,list):
            for child in x:walk(child)
    walk(v);return dict(counts)


def physics(v):
    assert v['kind']=='struct' and v['meta']['name']=='World'
    fields=v['values'];assert len({k for k,_ in fields})==len(fields)
    return dict(v,values=[p for p in fields if p[0]!='settlement'])


def raw_diff(a,b):
    ranges=[];start=None;n=max(len(a),len(b))
    for i in range(n):
        changed=i>=len(a) or i>=len(b) or a[i]!=b[i]
        if changed and start is None:start=i
        if not changed and start is not None:ranges.append([start,i]);start=None
    if start is not None:ranges.append([start,n])
    return dict(left_bytes=len(a),right_bytes=len(b),left_sha256=sha(a),right_sha256=sha(b),
        bytes_equal=a==b,differing_offset_count=sum(end-start for start,end in ranges),
        all_differing_same_offset_ranges_half_open=ranges)


def self_check():
    f=lambda bits:dict(kind='f64_bits',value=bits)
    m=lambda items:dict(kind='map',meta=dict(len=len(items)),values=items)
    key=lambda i:dict(kind='u32',value=str(i))
    a=m([[key(2),f('8000000000000000')],[key(1),f('0000000000000000')]])
    b=m(list(reversed(a['values'])))
    r=compare(a,b);assert not r['ordered_equal'] and r['map_keyed_value_bits_equal']
    b=m([[key(2),f('0000000000000000')],[key(1),f('0000000000000000')]])
    assert not compare(a,b)['map_keyed_value_bits_equal']
    seq=lambda xs:dict(kind='seq',meta=dict(len=len(xs)),values=xs)
    assert not compare(seq([key(1),key(2)]),seq([key(2),key(1)]))['map_keyed_value_bits_equal']
    assert raw_diff(b'abcde',b'abXdeY')['all_differing_same_offset_ranges_half_open']==[[2,3],[5,6]]
    dup=m([[key(1),f('0')],[key(1),f('1')]])
    assert compare(dup,dup)['duplicate_key_ambiguities']
    print('LOSSLESS_COMPARATOR_SELF_CHECK_PASS; zero World/native calls')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-check',action='store_true')
    p.add_argument('--capture',type=Path);p.add_argument('--old-prefix-receipt',type=Path)
    p.add_argument('--output',type=Path);a=p.parse_args()
    if a.self_check:self_check();return
    assert a.capture and a.output and a.old_prefix_receipt
    a.output.mkdir(parents=True,exist_ok=False)
    capture=read(a.capture/'capture-summary.json');assert capture['actual_world_ticks']==1280
    assert capture['actual_prefix_count']==1 and capture['actual_deserializations']==4 and capture['suffix_ticks']==0
    snapshots={};guards={}
    for label in LABELS:
        before=(a.capture/(label+'-before.bin')).read_bytes();after=(a.capture/(label+'-after.bin')).read_bytes()
        g=read(a.capture/(label+'-fields.json'))
        snapshots[label]=dict(before_bytes=len(before),after_bytes=len(after),before_sha256=sha(before),after_sha256=sha(after),
            field_graph_sha256=sha((a.capture/(label+'-fields.json')).read_bytes()),typed_node_inventory=inventory(g))
        guards[label]=before==after
        meta=read(a.capture/(label+'-metadata.json'));assert meta['inspection_mutation_guard_byte_equal']==guards[label]
        emit(a.output/(label+'-inventory-summary.json'),dict(snapshot=snapshots[label],metadata=meta))
        flags=read(a.capture/(label+'-observational.json'))['test_flags']
        assert not any(flags[k] for k in ('normal_block_enabled','projected_warm_flag','angular_block_enabled','old_active_chart_enabled','finite_stage_enabled'))
        assert flags['normal_block_counts']==[0,0]
    comparisons={};any_physics_diff=False;ambiguities=[]
    for left,right in PAIRS:
        name=left+'-vs-'+right
        x=read(a.capture/(left+'-fields.json'));y=read(a.capture/(right+'-fields.json'))
        result=compare(physics(x),physics(y))
        public=compare(read(a.capture/(left+'-public.json')),read(a.capture/(right+'-public.json')))
        observation=compare(read(a.capture/(left+'-observational.json')),read(a.capture/(right+'-observational.json')))
        # Preserve settlement separately from the physics view, not silently dropped.
        sx=dict(x['values'])['settlement'];sy=dict(y['values'])['settlement']
        settlement=compare(sx,sy)
        raw=raw_diff((a.capture/(left+'-before.bin')).read_bytes(),(a.capture/(right+'-before.bin')).read_bytes())
        emit(a.output/(name+'-raw-byte-diff.json'),raw)
        emit(a.output/(name+'-physics-field-diff.json'),result)
        emit(a.output/(name+'-public-getter-diff.json'),public)
        emit(a.output/(name+'-observational-diff.json'),observation)
        emit(a.output/(name+'-settlement-serialized-diff.json'),settlement)
        hasdiff=bool(result['differences'] or public['differences']);any_physics_diff|=hasdiff
        ambiguities.extend(result['duplicate_key_ambiguities'])
        comparisons[name]=dict(raw_bytes_equal=raw['bytes_equal'],raw_differing_offset_count=raw['differing_offset_count'],
            raw_diff_ranges=len(raw['all_differing_same_offset_ranges_half_open']),
            captured_physics_map_keyed_bits_equal=result['map_keyed_value_bits_equal'],
            captured_physics_ordered_graph_equal=result['ordered_equal'],physics_field_differences=len(result['differences']),
            public_getter_field_differences=len(public['differences']),
            inspected_maps=len(result['maps']),maps_with_order_difference=sum(not m['actual_iteration_order_equal'] for m in result['maps']),
            maps_with_keyed_content_difference=sum(not m['keyed_contents_equal'] for m in result['maps']),
            observational_differences=len(observation['differences']),serialized_settlement_differences=len(settlement['differences']))
    old=read(a.old_prefix_receipt);current=read(a.capture/'O-public.json')
    old_equal=all(struct.pack('>d',x)==struct.pack('>d',y) for x,y in zip(old['prefix_target_pose'],current['prefix_target_pose_f64']))
    old_equal=old_equal and struct.pack('>d',old['prefix_slip_m'])==struct.pack('>d',current['prefix_slip_f64'])
    summary=dict(schema='original52-prefix-identity-readonly-analysis-v1',snapshots=snapshots,comparisons=comparisons,
        actual_world_ticks=1280,actual_prefix_count=1,suffix_ticks=0,
        all_readonly_inspection_guards=all(guards.values()),inspection_guards=guards,
        H1='FALSIFIED_CAPTURED_PHYSICS_VALUE_DIFFERENCE' if any_physics_diff else 'NOT_FALSIFIED_FOR_CAPTURED_FIELDS_OPAQUE_CACHES_UNRESOLVED',
        any_captured_physics_value_bit_or_key_or_vector_order_difference=any_physics_diff,
        duplicate_key_ambiguities=ambiguities,old_prefix_public_pose_slip_bits_match=old_equal,
        old_receipt_comparison_is_ordinary_data_not_snapshot_input=True,
        opaque_unresolved=['private map allocation/capacity/hasher state not exposed by native Serialize',
                           'process-local topology/allocator caches not inspected; no continuation claim'],
        no_world_native_calls_in_analyzer=True,no_snapshot_or_original_gate_rewrite=True,
        previous_fivepath_RED_preserved=True,runtime_adopted=False,force_calibrated=False)
    emit(a.output/'analysis.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('snapshots','comparisons')},indent=2))
    print(json.dumps(comparisons,indent=2))
    if not all(guards.values()) or ambiguities:raise SystemExit('INCOMPLETE/RED: mutation/ambiguity; preserve capture, no rerun')


if __name__=='__main__':main()
