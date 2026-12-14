"""POST-CAPTURE readonly completeness audit of typed serde callback inventories.

Independently encode bincode1.3 fixed-width little-endian IN MEMORY, preserving
ALL captured map/vector orders, and compare with raw native output bytes. This
never writes/loads a World snapshot, canonicalizes data, or calls native code.
Not part of the pre-capture method; preserve the original capture/analysis.
"""
import argparse
import hashlib
import json
from pathlib import Path


def encode(n):
    k=n['kind']
    if k=='bool':return bytes([int(n['value'])])
    if k[0:1] in ('i','u') and k[1:].isdigit():
        width=int(k[1:]);return int(n['value']).to_bytes(width//8,'little',signed=k[0]=='i')
    if k in ('f32_bits','f64_bits'):return bytes.fromhex(n['value'])[::-1]
    if k=='char_u32':return chr(int(n['value'],16)).encode('utf-8')
    if k=='str':
        b=n['value'].encode('utf-8');return len(b).to_bytes(8,'little')+b
    if k=='bytes_hex':
        b=bytes.fromhex(n['value']);return len(b).to_bytes(8,'little')+b
    if k=='none':return b'\x00'
    if k=='some':return b'\x01'+encode(n['value'])
    if k in ('unit','unit_struct'):return b''
    if k=='unit_variant':return n['meta']['index'].to_bytes(4,'little')
    if k=='newtype_struct':return encode(n['value'])
    if k=='newtype_variant':return n['meta']['index'].to_bytes(4,'little')+encode(n['value'])
    if k in ('seq','tuple','tuple_struct','tuple_variant'):
        head=b''
        if k=='seq':
            assert n['meta']['len']==len(n['values']);head=len(n['values']).to_bytes(8,'little')
        if k=='tuple_variant':head=n['meta']['index'].to_bytes(4,'little')
        return head+b''.join(encode(x) for x in n['values'])
    if k=='map':
        assert n['meta']['len']==len(n['values'])
        return len(n['values']).to_bytes(8,'little')+b''.join(encode(key)+encode(value) for key,value in n['values'])
    if k in ('struct','struct_variant'):
        head=n['meta']['index'].to_bytes(4,'little') if k=='struct_variant' else b''
        return head+b''.join(encode(value) for field,value in n['values'])
    raise ValueError('unsupported exact serialized kind: '+k)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();cases={}
    for label in ('O','A1','B1','A2','B2'):
        fields=a.capture/(label+'-fields.json');actual=(a.capture/(label+'-before.bin')).read_bytes()
        encoded=encode(json.loads(fields.read_text()))
        cases[label]=dict(typed_graph_sha256=hashlib.sha256(fields.read_bytes()).hexdigest(),
            native_bytes=len(actual),encoded_bytes=len(encoded),byte_identical=actual==encoded,
            native_sha256=hashlib.sha256(actual).hexdigest(),
            independently_encoded_sha256=hashlib.sha256(encoded).hexdigest(),
            first_difference=next((i for i,(x,y) in enumerate(zip(actual,encoded)) if x!=y),None))
    complete=all(c['byte_identical'] for c in cases.values())
    result=dict(schema='post-capture-ordered-serde-stream-completeness-v1',cases=cases,
        all5_native_streams_independently_reproduced=complete,
        audit_was_designed_after_capture=True,original_frozen_capture_unchanged=True,
        output_snapshots_written=0,world_snapshots_loaded=0,native_calls=0,
        maps_or_vectors_reordered=False,old_gate_waived=False,opaque_cache_state_still_unresolved=True)
    with a.output.open('x') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not complete:raise SystemExit('INCOMPLETE: typed callback stream did not reproduce raw bytes; no physical rerun')


if __name__=='__main__':main()
