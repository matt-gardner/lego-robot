"""Deterministic rawbit numeric projection of frozen passive records; no native import."""
from pathlib import Path
import hashlib
import json
import math
import struct
import sys
sys.dont_write_bytecode=True
from decode_continuation_view import decode

SOURCE_SHA='f96c9f6bc29ced96a3c568cb689056cff548097ad46a71106d6c75583d6b1bd7'
INPUT_SHA='e7b39ed89fe72a21a8cd47ccc3bc16c6db05810d0147493f7d770b8b28e34b02'
END_SHA='b9790ad197565b8f30ca868aef8a41aa9507665db8a6156e80e9104ed27932d0'
TRACE_SHA='1aa0e4d07ef2cf002827fdb429c6e6516a5ba8a3a72a714c40e76b748a2269e5'
FIELDS=['approach_speed','angular','spin_response','torque','gap','slot','arm','normal','jac','response','k','impulse']
def sha(data):return hashlib.sha256(data).hexdigest()
def field(node,name):return dict(node['values'])[name]
def bits(n):
    assert n['kind']=='f64_bits' and len(n['value'])==16
    assert math.isfinite(struct.unpack('>d',bytes.fromhex(n['value']))[0])
    return n['value']
def uint(n):assert n['kind']=='u64';return int(n['value'])
def vector(n,size):assert n['kind'] in ('tuple','seq') and n['meta']['len']==size;return [bits(v) for v in n['values']]
def row(n):
    assert n['kind']=='struct' and n['meta']=={'name':'Row','len':12}
    f=dict(n['values']);assert list(f)==FIELDS
    result={}
    for key in FIELDS:
        v=f[key]
        if key in ('gap','approach_speed'):result[key]=bits(v)
        elif key=='slot':assert v['kind']=='tuple' and v['meta']['len']==4;result[key]=[uint(a) for a in v['values']]
        else:result[key]=vector(v,18 if key in ('angular','spin_response','jac','response') else 9 if key=='k' else 3)
    return result

def state(packet):
    assert packet['kind']=='struct' and packet['meta']=={'name':'PassivePacket','len':4}
    r=field(packet,'robot');all_bodies=field(packet,'bodies')['values'];assert len(all_bodies)==101
    bodies=[]
    for n in all_bodies:
        assert n['kind']=='struct' and n['meta']=={'name':'Body','len':4}
        f=dict(n['values']);assert list(f)==['velocity','spin','inverse_mass','inverse_inertia']
        bodies.append({'velocity':vector(f['velocity'],3),'spin':vector(f['spin'],3),'inverse_mass':bits(f['inverse_mass']), 'inverse_inertia':vector(f['inverse_inertia'],9)})
    rows=[row(v) for v in field(r,'rows')['values']]
    assert [v['slot'] for v in rows]==[[4,52,4,0],[5,52,0,0],[5,52,3,0]]
    assert field(r,'paired')=={'kind':'bool','value':True} and field(r,'legacy')=={'kind':'bool','value':False} and field(r,'original')=={'kind':'bool','value':False}
    assert uint(field(r,'target'))==52
    return {'q':vector(field(r,'q'),6),'dq':vector(field(r,'dq'),6),'rows':rows,'bodies':bodies}
def static(s):
    return {'q':s['q'],'rows':[{k:v for k,v in r.items() if k not in ('impulse','torque')} for r in s['rows']],
            'bodies':[{k:v for k,v in b.items() if i!=52 or k not in ('velocity','spin')} for i,b in enumerate(s['bodies'])]}
def dynamic(s):
    return {'dq':s['dq'],'body_velocity':s['bodies'][52]['velocity'],'body_spin':s['bodies'][52]['spin'],
            'impulses':[r['impulse'] for r in s['rows']],'torques':[r['torque'] for r in s['rows']]}
def dump(path,obj):
    with path.open('x') as out:json.dump(obj,out,separators=(',',':'),sort_keys=True);out.write('\n')
def main():
    capture=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
    data=(capture/'physical/stage-events.typed').read_bytes();assert sha(data)==SOURCE_SHA
    expected_sequences={157+4*i for i in range(256)}|{158+4*i for i in range(256)}
    wanted=expected_sequences|{154,155,1180,1181};records={};trace=hashlib.sha256();i=8
    assert data[:8]==b'LGSTG1\0\0'
    with (out/'expected-512-raw-records.concatenate').open('xb') as raw:
        while i<len(data):
            seq,tick,n=struct.unpack('<QQQ',data[i:i+24]);record=data[i:i+24+n];payload=data[i+24:i+24+n]
            assert len(payload)==n
            if seq in expected_sequences:trace.update(record);raw.write(record)
            if seq in wanted:
                assert tick==1280
                envelope,obs=decode(payload,b'');assert obs=={'kind':'unit'}
                f=dict(envelope['values']);assert uint(f['sequence'])==seq and uint(f['prepare_step'])==1280
                records[seq]=(f['event'],f['data'],sha(payload))
                if seq in (154,1180,1181):
                    with (out/f'raw-record-{seq}.packet').open('xb') as target:target.write(record)
            i+=24+n
    assert trace.hexdigest()==TRACE_SHA and records[154][2]==INPUT_SHA and records[1181][2]==END_SHA
    assert records[154][0]['meta']['variant']=='LocalBegin' and records[1181][0]['meta']['variant']=='LocalEnd'
    original=state(records[154][1]);immutable=static(original);initial_dynamic=dynamic(original)
    # Experiment flags asserted from actual immutable captured public observation.
    observations=json.loads((capture/'physical/boundary0-O-observations.json').read_text())
    flags_node=field(observations,'test_flags');assert flags_node['kind']=='map'
    observed_flags={key['value']:value for key,value in flags_node['values']}
    for key in ('normal_block_enabled','projected_warm_flag','angular_block_enabled','old_active_chart_enabled','finite_stage_enabled'):
        assert observed_flags[key]=={'kind':'bool','value':False}
    assert [uint(v) for v in observed_flags['normal_block_counts']['values']]==[0,0]
    assert uint(field(records[155][0],'limit'))==256 and uint(field(records[155][0],'contacts'))==0
    assert field(records[155][0],'warm_start')=={'kind':'bool','value':False}
    assert bits(field(records[155][0],'tolerance'))=='3eb0c6f7a0b5ed8d'
    local_extra=field(records[154][1],'extra')['values'];assert uint(local_extra[0])==256 and local_extra[1]['values']==[]
    flags={'paired':True,'legacy':False,'original':False,'normal_block':False,'angular_block':False,'projected_warm':False,'old_active':False,'finite':False}
    provenance={'stage_stream_sha256':SOURCE_SHA,'input_payload_sha256':INPUT_SHA,'expected_512_records_sha256':TRACE_SHA,'local_end_payload_sha256':END_SHA}
    input_packet={'schema':'legophys-local256-input-v1','source':provenance,'prepare_step':1280,'target':52,'flags':flags,
                  'local_contacts':0,'sweeps':256,'tolerance_bits':'3eb0c6f7a0b5ed8d','state':original}
    assert uint(records[155][0]['values'][0][1])==256
    expected=[];previous=initial_dynamic
    for step in range(256):
        begin=157+4*step;end=158+4*step
        eb,db,_=records[begin];ee,de,_=records[end]
        assert eb['meta']['variant']=='ArmSweepBegin' and ee['meta']['variant']=='ArmSweepEnd'
        before=state(db);after=state(de)
        assert static(before)==immutable==static(after)
        before_dyn=dynamic(before);after_dyn=dynamic(after);assert before_dyn==previous
        residual=bits(field(ee,'max_update_squared'));assert struct.unpack('>d',bytes.fromhex(residual))[0]>1e-12
        expected.append({'sweep':step+1,'begin_sequence':begin,'end_sequence':end,'before':before_dyn,'after':after_dyn,'update_squared':residual})
        previous=after_dyn
    final=state(records[1181][1]);assert static(final)==immutable and dynamic(final)==previous
    returned=bits(field(records[1180][0],'returned_update_norm'))
    expected_packet={'schema':'legophys-local256-expected-v1','source':provenance,'static_fields_verified_unchanged':True,
        'sweeps':expected,'local_end':dynamic(final),'local_end_sequence':1181,'returned_update_norm':returned}
    dump(out/'input.json',input_packet);dump(out/'expected.json',expected_packet)
    receipt={'schema':'local256-numeric-projection-provenance-v1','source':provenance,'input_sequence':154,'expected_states':512,
        'all_static_numeric_fields_rawbit_verified_unchanged':True,'source_legacy_original_paired':[False,False,True],
        'native_World_loads_constructions_steps_or_row_core_calls':0,
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())} for p in out.iterdir() if p.is_file()}}
    dump(out/'provenance.json',receipt)
    print(json.dumps({'output':str(out),'input':receipt['files']['input.json'],'expected':receipt['files']['expected.json'],
                     'provenance_sha256':sha((out/'provenance.json').read_bytes()),'native_row_core_calls':0},indent=2))
if __name__=='__main__':main()
