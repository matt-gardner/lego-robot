"""Independent PURE passive-stage sidecar decoder; NEVER a native World loader."""
import argparse
import json
from pathlib import Path
import struct
from decode_continuation_view import decode

PAYLOAD_CAP=15*1024*1024//2
EVENT_CAP=65536
STAGE_CAP=8*1024**3-512*1024**2-128*1024**2
EVENT_NAMES=('TickBegin','BeforeActuation','AfterActuation','AfterWarm','GlobalBegin','GlobalEnd','LocalBegin','LocalEnd',
             'ArmBegin','ArmEnd','DriftBegin','DriftEnd','RepairBegin','RepairEnd','TickEnd','SolveBegin','SweepBegin',
             'SweepEnd','SolveEnd','ArmSweepBegin','ArmSweepEnd','LinearVelocity','LinearPosition','JointIntegrate',
             'ArmRepairBegin','ArmRepairEnd','PileRepairBegin','PileRepairEnd')
EVENT_FIELDS={'SolveBegin':{'limit':'u64','tolerance':'f64_bits','warm_start':'bool','contacts':'u64'},
              'SweepEnd':{'max_update_squared':'f64_bits'},'SolveEnd':{'returned_update_norm':'f64_bits'},
              'ArmSweepEnd':{'max_update_squared':'f64_bits'},'JointIntegrate':{'joint':'u64'}}

def value(node):
    kind=node['kind']
    if kind.startswith(('u','i')) and kind[1:].isdigit():return int(node['value'])
    if kind=='bool' or kind=='str':return node['value']
    if kind=='f64_bits':return struct.unpack('>d',bytes.fromhex(node['value']))[0]
    raise ValueError('not an event-metadata scalar')

class Machine:
    def __init__(self):self.phase=0;self.tick=None;self.done=0;self.solve=None;self.sweep=False;self.arm=False;self.arm_seen=False;self.repair=None;self.joint=0;self.stage_calls=0;self.calls=[]
    def event(self,name,args,tick):
        if name=='TickBegin':
            if self.phase not in (0,15) or tick!=1280+self.done or self.done>=2:raise ValueError('tick order/count')
            self.tick=tick;self.phase=1;return
        if tick!=self.tick:raise ValueError('tick changed inside events')
        linear={'BeforeActuation':(1,2),'AfterActuation':(2,3),'AfterWarm':(3,4),'DriftBegin':(10,11),'DriftEnd':(11,12),'RepairBegin':(12,13)}
        if name in linear:
            before,after=linear[name]
            if self.phase!=before:raise ValueError('phase ordering')
            self.phase=after;return
        if name=='GlobalBegin' and self.phase==4:self.phase=5;self.stage_calls=0;return
        if name=='GlobalEnd' and self.phase==5 and self.solve is None and self.stage_calls>=1:self.phase=6;return
        if name=='LocalBegin' and self.phase==6:self.phase=7;self.stage_calls=0;return
        if name=='LocalEnd' and self.phase==7 and self.solve is None and self.stage_calls==1:self.phase=8;return
        if name=='ArmBegin' and self.phase in (6,8):self.phase=9;self.joint=0;return
        if name=='JointIntegrate' and self.phase==9 and args=={'joint':self.joint} and self.joint<6:self.joint+=1;return
        if name in ('LinearVelocity','LinearPosition') and self.phase==9:return
        if name=='ArmEnd' and self.phase==9 and self.joint==6:self.phase=10;return
        if name=='SolveBegin' and self.phase in (5,7) and self.solve is None:
            if set(args)!={'limit','tolerance','warm_start','contacts'} or args['limit']<=0 or len(self.calls)>=8 or self.stage_calls>=2:raise ValueError('solve metadata/count')
            self.solve=dict(args,tick=tick,local=self.phase==7,actual_sweeps=0,arm_sweeps=0);self.stage_calls+=1;return
        if name=='SweepBegin' and self.solve is not None and not self.sweep:
            if self.solve['actual_sweeps']>=self.solve['limit']:raise ValueError('sweep count')
            self.solve['actual_sweeps']+=1;self.sweep=True;self.arm_seen=False;return
        if name=='ArmSweepBegin' and self.sweep and not self.arm and not self.arm_seen:self.arm=True;self.arm_seen=True;self.solve['arm_sweeps']+=1;return
        if name=='ArmSweepEnd' and self.arm and set(args)=={'max_update_squared'}:self.arm=False;return
        if name=='SweepEnd' and self.sweep and not self.arm and set(args)=={'max_update_squared'}:self.sweep=False;return
        if name=='SolveEnd' and self.solve is not None and not self.sweep and not self.arm and self.solve['actual_sweeps']>0 and set(args)=={'returned_update_norm'}:
            if self.solve['actual_sweeps']<self.solve['limit'] and not args['returned_update_norm']<=self.solve['tolerance']:raise ValueError('inconsistent early solve return')
            self.solve.update(args);self.calls.append(self.solve);self.solve=None;return
        if name in ('ArmRepairBegin','PileRepairBegin') and self.phase==13 and self.repair is None:self.repair=name;return
        if name in ('ArmRepairEnd','PileRepairEnd') and self.phase==13 and self.repair==name.replace('End','Begin'):self.repair=None;return
        if name=='RepairEnd' and self.phase==13 and self.repair is None:self.phase=14;return
        if name=='TickEnd' and self.phase==14:self.phase=15;self.done+=1;return
        raise ValueError('repeated/missing/out-of-order event: '+name)

def inspect(path):
    path=Path(path)
    if path.stat().st_size>STAGE_CAP:raise ValueError('stage file cap')
    machine=Machine();count=0;payload_bytes=0;signedzero=0
    with path.open('rb') as stream:
        if stream.read(8)!=b'LGSTG1\0\0':raise ValueError('not passive stage v1')
        while True:
            header=stream.read(24)
            if not header:break
            if len(header)!=24:raise ValueError('partial stage header')
            seq,tick,n=struct.unpack('<QQQ',header)
            if seq!=count or count>=EVENT_CAP or n>PAYLOAD_CAP:raise ValueError('sequence/payload/event cap')
            payload=stream.read(n)
            if len(payload)!=n:raise ValueError('partial stage payload')
            envelope,observation=decode(payload,b'')
            if envelope.get('kind')!='struct' or envelope.get('meta')!={'name':'Envelope','len':5} or observation!={'kind':'unit'}:raise ValueError('event envelope schema')
            fields=dict(envelope['values'])
            if list(fields)!=['schema','sequence','prepare_step','event','data'] or fields['schema']['kind']!='str' or fields['sequence']['kind']!='u64' or fields['prepare_step']['kind']!='u64' or value(fields['schema'])!='passive-stage-event-v1' or value(fields['sequence'])!=seq or value(fields['prepare_step'])!=tick:raise ValueError('event envelope fields')
            event=fields['event'];meta=event.get('meta',{})
            if meta.get('name')!='Event' or meta.get('variant') not in EVENT_NAMES or meta.get('index')!=EVENT_NAMES.index(meta['variant']):raise ValueError('wrong event enum type/name/index')
            expected=EVENT_FIELDS.get(meta['variant'],{})
            if event['kind']=='unit_variant' and not expected:args={}
            elif event['kind']=='struct_variant':
                fields_and_types={k:v['kind'] for k,v in event['values']}
                if list(fields_and_types.items())!=list(expected.items()) or meta.get('len')!=len(expected):raise ValueError('event metadata field/type/order mismatch')
                args={k:value(v) for k,v in event['values']}
            else:raise ValueError('wrong event enum encoding')
            machine.event(meta['variant'],args,tick)
            # PURE stream fixture is a tuple of ordinary doubles, including -0.
            if fields['data'].get('kind')=='tuple':signedzero+=sum(v.get('kind')=='f64_bits' and v.get('value')=='8000000000000000' for v in fields['data']['values'])
            count+=1;payload_bytes+=n
    return {'schema':'independent-passive-stage-sidecar-audit-v1','event_records':count,'typed_payload_bytes':payload_bytes,
            'completed_ticks':machine.done,'complete_event_order':machine.done==2 and machine.phase==15,
            'calls':machine.calls,'signed_zero_bits_preserved_in_opaque_fixture':signedzero,
            'native_World_loads_constructions_or_steps':0,
            'not_a_physical_law_residual_or_force_certificate':True}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True,type=Path);parser.add_argument('--output',required=True,type=Path);a=parser.parse_args()
    result=inspect(a.input)
    if not result['complete_event_order']:raise ValueError('incomplete ordinary stream; preserve partial file')
    with a.output.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
