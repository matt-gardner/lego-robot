"""Independent PURE decoder of comparison views/order/deltas, NEVER nativeWorld.

These self-describing sidecars are not native snapshots. No legophys import,
World constructor/deserialization, solver, CLI action or physics call exists.
"""
import argparse
import json
from pathlib import Path


class Reader:
    def __init__(self,data):self.data=data;self.i=0
    def take(self,n):
        if n<0 or self.i+n>len(self.data):raise ValueError('truncated typed sidecar')
        b=self.data[self.i:self.i+n];self.i+=n;return b
    def uint(self,n=8):return int.from_bytes(self.take(n),'little')
    def text(self):return self.take(self.uint(4)).decode('utf-8')


def order_records(data):
    r=Reader(data);maps={};observer=None
    while r.i<len(data):
        tag=r.uint(1)
        if tag==1:
            mid=r.uint();kind=r.uint(4);n=r.uint()
            if mid in maps or kind not in (3,4) or n>4096:raise ValueError('bad/duplicate order metadata')
            keys=[r.take(r.uint()) for _ in range(n)]
            if len(set(keys))!=len(keys):raise ValueError('duplicate order key')
            maps[mid]=(kind,keys)
        elif tag==2:
            if observer is not None:raise ValueError('multiple observer identity exclusions')
            observer=r.uint()
        else:raise ValueError('unknown order telemetry tag')
    return maps,observer


def allowed(ctx):
    for owner in ('Pair','Cache'):
        prefix=[('s','World'),('f','cache'),('mv',),('s','Pair')] if owner=='Pair' else [('s','World'),('f','robot'),('s','Robot'),('f','cache'),('mv',),('s','Cache')]
        for kind,name in ((3,'CompositeShapeCompositeShapeContactManifoldsWorkspace'),(4,'CompositeShapeShapeContactManifoldsWorkspace')):
            if ctx==prefix+[('f','workspace'),('v','TypedWorkspaceData',kind,name),('s',name),('f','sub_detectors')]:return kind
    return None


def cache_key_type(k):return k.get('kind')=='tuple' and k['meta']['len']==2 and all(x['kind']=='u64' for x in k['values'])


def decode(view,order,restore_actual=True):
    maps,observer=order_records(order);used=set();r=Reader(view);mid_counter=0;holes=0
    def node(ctx):
        nonlocal mid_counter,holes
        tag=r.uint(1)
        if tag==0:return dict(kind='unit')
        if tag==1:
            v=r.uint(1)
            if v not in (0,1):raise ValueError('invalid bool')
            return dict(kind='bool',value=bool(v))
        ints={2:('i8',1),3:('i16',2),4:('i32',4),5:('i64',8),6:('i128',16),7:('u8',1),8:('u16',2),9:('u32',4),10:('u64',8),11:('u128',16)}
        if tag in ints:
            k,n=ints[tag];return dict(kind=k,value=str(int.from_bytes(r.take(n),'little',signed=k[0]=='i')))
        if tag in (12,13):
            n=4 if tag==12 else 8;return dict(kind='f32_bits' if n==4 else 'f64_bits',value=f'{r.uint(n):0{n*2}x}')
        if tag==14:return dict(kind='char_u32',value=f'{r.uint(4):08x}')
        if tag in (15,16):
            b=r.take(r.uint());return dict(kind='str' if tag==15 else 'bytes_hex',value=b.decode('utf-8') if tag==15 else b.hex())
        if tag==17:return dict(kind='none')
        if tag==18:return dict(kind='some',value=node(ctx))
        if tag==19:return dict(kind='unit_struct',meta=dict(name=r.text()))
        if tag==20:
            name=r.text();i=r.uint(4);variant=r.text();return dict(kind='unit_variant',meta=dict(name=name,index=i,variant=variant))
        if tag in (21,22):
            name=r.text();meta=dict(name=name)
            if tag==22:meta.update(index=r.uint(4),variant=r.text())
            child_ctx=ctx+[('n',name)] if tag==21 else ctx+[('v',name,meta['index'],meta['variant'])]
            return dict(kind='newtype_struct' if tag==21 else 'newtype_variant',meta=meta,value=node(child_ctx))
        if tag in (23,24,25,26):
            kinds={23:'seq',24:'tuple',25:'tuple_struct',26:'tuple_variant'};meta={};child_ctx=ctx
            if tag>=25:meta['name']=r.text()
            if tag==26:meta.update(index=r.uint(4),variant=r.text())
            if tag==25:child_ctx=ctx+[('n',meta['name'])]
            if tag==26:child_ctx=ctx+[('v',meta['name'],meta['index'],meta['variant'])]
            meta['len']=r.uint()
            if meta['len']>len(r.data)-r.i:raise ValueError('impossible container count')
            return dict(kind=kinds[tag],meta=meta,values=[node(child_ctx+[('i',)]) for _ in range(meta['len'])])
        if tag in (28,29):
            name=r.text();meta=dict(name=name)
            if tag==29:meta.update(index=r.uint(4),variant=r.text())
            meta['len']=r.uint();fields=[];parent=ctx+[('s',name)] if tag==28 else ctx+[('v',name,meta['index'],meta['variant'])]
            if meta['len']>len(r.data)-r.i:raise ValueError('impossible field count')
            for _ in range(meta['len']):
                field=r.text();fields.append([field,node(parent+[('f',field)])])
            return dict(kind='struct' if tag==28 else 'struct_variant',meta=meta,values=fields)
        if tag in (27,30):
            mid=r.uint();n=r.uint()
            if mid!=mid_counter or n>len(r.data)-r.i:raise ValueError('map identity/count mismatch')
            mid_counter+=1;entries=[];key_bytes=[]
            for _ in range(n):
                start=r.i;key=node(ctx+[('mk',)]);key_bytes.append(r.data[start:r.i]);val=node(ctx+[('mv',) if cache_key_type(key) else ('mvo',)])
                entries.append([key,val])
            if tag==30:
                kind=allowed(ctx)
                if kind is None or mid not in maps or maps[mid][0]!=kind:raise ValueError('unapproved typed/path map-order exception')
                actual=maps[mid][1]
                if len(set(key_bytes))!=n or set(actual)!=set(key_bytes):raise ValueError('order/content key mismatch')
                for key,val in entries:
                    ok=(key['kind']=='u32') if kind==4 else (key['kind']=='tuple' and key['meta']['len']==2 and all(k['kind']=='u32' for k in key['values']))
                    if not ok or val['kind']!='struct' or val['meta']!={'name':'SubDetector','len':2}:raise ValueError('unapproved allowed-map entry type')
                    if [x[0] for x in val['values']]!=['manifold_id','timestamp'] or [x[1]['kind'] for x in val['values']]!=['u64','bool']:raise ValueError('unapproved allowed-map fields')
                used.add(mid)
                if restore_actual:
                    bykey=dict(zip(key_bytes,entries));entries=[bykey[k] for k in actual]
            elif mid in maps:raise ValueError('order telemetry for nonwhitelisted map')
            return dict(kind='map',meta=dict(len=n),values=entries)
        if tag==31:
            expected=[('s','ContinuationObservations'),('f','impulse_observer'),('s','ObserverInspection'),('f','instance_id')]
            if ctx!=expected or observer is None:raise ValueError('observer exclusion overreach/missing actual ID')
            holes+=1
            return dict(kind='u64',value=str(observer))
        raise ValueError(f'unknown typed sidecar tag{tag}')
    if r.take(8)!=b'LGCMPV1\x00':raise ValueError('not a comparison-view v1 sidecar')
    world_len=r.uint();world=node([])
    if r.i!=16+world_len:raise ValueError('whole World callback span missing/extra')
    observations=node([])
    if r.i!=len(view) or used!=set(maps) or holes!=int(observer is not None):raise ValueError('unconsumed/omitted typed data or exclusions')
    return world,observations


def apply_delta(old,data):
    r=Reader(data);previous=r.uint();n=r.uint();count=r.uint()
    if previous!=len(old) or n>16*1024*1024:raise ValueError('wrong delta base/cap')
    out=bytearray(old[:n]);out.extend(b'\x00'*(n-len(out)));last=0
    for _ in range(count):
        start=r.uint();size=r.uint();end=start+size
        if start<last or end>n:raise ValueError('overlapping/out-of-range delta')
        out[start:end]=r.take(size);last=end
    if r.i!=len(data):raise ValueError('delta trailing bytes')
    return bytes(out)


def iter_delta_file(path):
    """Stream/reconstruct concatenated comparison sidecar records, not Worlds."""
    old=b''
    with Path(path).open('rb') as f:
        record=0
        while True:
            header=f.read(24)
            if not header:return
            if len(header)!=24:raise ValueError('truncated delta log header')
            previous=int.from_bytes(header[:8],'little');size=int.from_bytes(header[8:16],'little');count=int.from_bytes(header[16:],'little')
            if previous!=len(old) or size>16*1024*1024 or count>size+1:raise ValueError('delta log base/size/count cap')
            out=bytearray(old[:size]);out.extend(b'\x00'*(size-len(out)));last=0
            for _ in range(count):
                span=f.read(16)
                if len(span)!=16:raise ValueError('truncated delta log span')
                start=int.from_bytes(span[:8],'little');n=int.from_bytes(span[8:],'little');end=start+n
                if start<last or end>size:raise ValueError('delta log range')
                payload=f.read(n)
                if len(payload)!=n:raise ValueError('truncated delta log payload')
                out[start:end]=payload;last=end
            old=bytes(out);yield record,old;record+=1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pure',type=Path,required=True);p.add_argument('--capture',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cases={}
    for label in ('O','A1','B1','A2','B2'):
        view=(a.pure/(label+'-pure-replayed.view')).read_bytes();order=(a.pure/(label+'-pure-replayed.order')).read_bytes()
        world,observations=decode(view,order,True)
        expected=json.loads((a.capture/(label+'-fields.json')).read_text())
        expected_obs=a.pure/(label+'-pure-expected-observations.json')
        if not expected_obs.exists():raise ValueError('missing exact expected observation callback graph')
        obs_equal=observations==json.loads(expected_obs.read_text())
        cases[label]=dict(every_typed_world_field_bit_and_actual_map_order_exact=world==expected,
            every_typed_observation_field_and_actual_id_exact=obs_equal,
            no_native_world_instantiated_or_loaded=True,view_bytes=len(view),order_bytes=len(order))
        if world!=expected or obs_equal is False:raise ValueError('independent typed decoder lost/changed captured data: '+label)
    mutation=json.loads((a.pure/'static-geometry-bit-mutation.json').read_text())
    modified=json.loads((a.capture/'O-fields.json').read_text());parts=mutation['pointer'].split('/')[1:];target=modified
    for part in parts[:-1]:target=target[int(part)] if isinstance(target,list) else target[part]
    leaf=int(parts[-1]) if isinstance(target,list) else parts[-1]
    if target[leaf]!=mutation['before']:raise ValueError('mutation descriptor does not match captured original input')
    target[leaf]=mutation['after']
    decoded_mutation,decoded_obs=decode((a.pure/'static-geometry-bit-mutated.view').read_bytes(),(a.pure/'static-geometry-bit-mutated.order').read_bytes(),True)
    if decoded_mutation!=modified or decoded_obs!=json.loads((a.pure/'O-pure-expected-observations.json').read_text()):raise ValueError('static geometry bit/delta proof lost fields')
    delta_results={}
    for stem in ('static-geometry-bit','real-order-change'):
        before=a.pure/(stem+'-before.bytes');after=a.pure/(stem+'-after.bytes');d=a.pure/(stem+'.delta')
        if d.exists():
            delta_results[stem]=apply_delta(before.read_bytes(),d.read_bytes())==after.read_bytes()
            if not delta_results[stem]:raise ValueError('independent delta decoder failed')
    sequence=list(iter_delta_file(a.pure/'three-record-pure-comparison.delta'))
    expected_sequence=[(a.pure/'static-geometry-bit-before.bytes').read_bytes(),(a.pure/'static-geometry-bit-after.bytes').read_bytes(),(a.pure/'static-geometry-bit-before.bytes').read_bytes()]
    if [v for _,v in sequence]!=expected_sequence:raise ValueError('streaming multi-record delta reconstruction failed')
    result=dict(schema='independent-pure-continuation-view-losslessness-v1',cases=cases,delta_reconstruction=delta_results,
        streaming_three_record_delta_log_exact=True,
        no_world_construction_deserialization_steps=True,no_native_solver_projection_map_lu_calls=True,
        native_World_snapshot_or_executable_physics_objects_written_or_loaded=False,static_geometry_mutation_full_projection_exact=True,all5_world_projections_exact=all(c['every_typed_world_field_bit_and_actual_map_order_exact'] for c in cases.values()))
    with a.output.open('x') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
