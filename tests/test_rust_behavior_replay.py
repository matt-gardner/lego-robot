"""Ordinary files and FAKE backend ONLY. Never invoke FutureNativeBackend."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest
from so101 import rust_behavior_replay as r


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False)+'\n')
    return path


def pin(path): return {'path':str(path),'bytes':path.stat().st_size,'sha256':r.digest(path)}


class FakeBackend:
    mode='mock'
    def __init__(self, fault=None):
        self.fault=fault; self.log=[]; self.ready=False
        self._counts={'steps':0,'controls':0,'restores':0}
    def verify_identity(self,expected,providers):
        self.log.append(('identity',))
        if self.fault=='identity': raise r.ContentError('MOCK_IDENTITY_FAILURE')
        assert expected['package_version']=='0.4.0' and expected['native_sha256']==r.NATIVE_SHA
        self.ready=True
    def counters(self): return dict(self._counts)
    def tick(self, world): return world['tick']
    def portable_token(self,world): return str(world['tick'])
    def restore_initial(self,entry):
        assert self.ready; self.log.append(('initial',entry['root'])); self._counts['restores']+=1
        return {'tick':entry['initial_tick']}
    def replay_completed(self,world,entry,command):
        self.log.append(('command',entry['root'],command['ordinal']))
        comparisons=[]
        for event in command['events']:
            if event['kind']!='completed':continue
            self.log.append(('completed',entry['root'],event['decision_id']))
            self._counts['steps']+=event['native_ticks'];self._counts['controls']+=event['rows'];self._counts['restores']+=1
            world['tick']=event['end_tick'];sha=event['snapshot_after']['sha256']
            comparisons.append({'decision_id':event['decision_id'],'original_sha256':sha,
                'replay_sha256':('b'*64 if sha!='b'*64 else 'a'*64),'bytes_identical':False})
        if self.fault=='counter':self._counts['steps']+=1
        if self.fault=='tick':world['tick']+=1
        if self.fault=='snapshot_flag':comparisons[0]['replay_sha256']=comparisons[0]['original_sha256']
        return world,{'native_ticks':command['native_ticks'],'release_geometry_ticks':command['release_ticks'],
            'constant_hold_ticks':command['hold_ticks'],'snapshot_byte_comparisons':comparisons,
            'observer_readonly':self.fault!='observer','portable_boundaries_verified':self.fault!='portable'}
    def check_refusal(self,world,event):
        self.log.append(('refusal',event['decision_id']))
        if self.fault=='refusal_control':self._counts['controls']+=1
        if self.fault=='refusal_state':world['tick']+=1
    def measure_and_complete(self,world,entry,command,previous):
        self.log.append(('geometry',entry['root'],command['ordinal']))
        if command['phrase']=='place':
            assert previous['phrase']=='grasp' and previous['status']=='success'
            assert previous['end_tick']==command['start_tick']
        q=r.load(command['qualification']['path']); measured=copy.deepcopy(q['measurements'])
        if self.fault=='geometry':measured['private_payload']='SYNTHETIC_DIFFERENT_PRIVATE_MARKER'
        checks={k:v for k,v in q['checks'].items() if k!='all_decisions_completed'}
        if self.fault=='outcome_fields':checks['unknown_nonpublic']=[]
        status='failed' if any(v is False for v in checks.values()) else 'success'
        if self.fault=='arbitrary_grade':status='failed' if status=='success' else 'success'
        return measured,{'status':status,'checks':checks},q
    def verify_contract(self,entry,command):
        self.log.append(('contract',entry['root'],command['ordinal']))
        return command['structural_starts']+int(self.fault=='contract')
    def close(self): self.log.append(('close',))


@pytest.fixture
def mock_plan(tmp_path):
    marker=put(tmp_path/'mock-source.json',{'ordinary_mock_input':True})
    counts=((6,17,7,9),(7,17,7,3),(7,17,7,9),(6,17,6,10))
    rows=((58,144,62,84),(64,144,62,16),(66,144,62,82),(60,144,52,95))
    worlds=[]; allpins=[pin(marker)]
    for wi in range(4):
        root=tmp_path/f'seed-{120+wi}';commands=[];tick=identifier=0
        for ci,requested in enumerate(counts[wi],1):
            start=tick;events=[];positive=not(ci==4 and wi!=2)
            rejected=int(wi==1 and ci==4);executed=requested-rejected;nrows=rows[wi][ci-1]
            for k in range(requested):
                identifier+=1;n=nrows//executed+int(k<nrows%executed) if k<executed else 0
                before=tick;tick+=n*200
                snapshot=put(root/f'decision-{identifier:03d}/after.snapshot04',{'fake_snapshot':identifier}) if n else None
                frame=put(root/f'decision-{identifier:03d}/frames.jsonl',{'fake_tape_only':True}) if n else None
                events.append({'decision_id':identifier,'kind':'completed' if n else 'rejected_before_motion',
                    'frames':pin(frame) if frame else None,'snapshot_after':pin(snapshot) if snapshot else None,
                    'safe_snapshot_before':events[-1]['snapshot_after'] if events else pin(marker),
                    'start_tick':before,'end_tick':tick,'rows':n,'native_ticks':n*200,'release_ticks':n*200,
                    'hold_ticks':0})
            checks={'native_tick_geometry_safe':True,'fresh_lm_terminal_image_confirmed':True,'at_destination':True}
            if not positive and not rejected:checks['at_destination']=False
            if rejected:checks['all_decisions_completed']=False
            q=put(root/f'command-{ci:03d}/qualification.json',{'status':'success' if positive else 'failed',
                'checks':checks,'requested_decisions':requested,'executed_decisions':executed,
                'rejected_decisions':rejected,'measurements':{'private_payload':'SYNTHETIC_PRIVATE_NEVER_OUTPUT'}})
            allpins.append(pin(q));hold=0 if ci==1 or rejected else 2400
            commands.append({'ordinal':ci,'phrase':('view','grasp','place','push')[ci-1],
                'qualification':pin(q),'events':events,'start_tick':start,'end_tick':tick,'rows':nrows,
                'native_ticks':nrows*200,'release_ticks':nrows*200,'hold_ticks':hold,
                'structural_starts':max(0,nrows-53) if positive else 0})
        worlds.append({'root':str(root),'initial_tick':0,'commands':commands})
    return {'schema':'rust-lm-exact007-native-audit-source-plan-v1','counts':{'completed_decisions':151,'zero_tick_refusals':1},
        'input_pins':allpins,'worlds':worlds,'expected_runtime':{'package_version':'0.4.0','native_sha256':r.NATIVE_SHA},
        'provider_counterparts_never_executable':[],'admitted':False}


def run(plan,backend,tmp_path):return r.orchestrate(plan,backend,allowed_roots=[tmp_path])


def test_exact_order_all151_complete_and_one_zero_tick_refusal(mock_plan,tmp_path):
    backend=FakeBackend();report=run(mock_plan,backend,tmp_path)
    assert backend.log[0]==('identity',) and backend.log[-1]==('close',)
    assert report['counts']['attempts']==16 and report['counts']['completed_decisions']==151
    assert report['counts']['zero_tick_refusals']==1 and report['counts']['original_snapshot_restores']==155
    assert report['counts']['controls']==1339 and report['counts']['native_ticks']==267800
    assert len([x for x in backend.log if x[0]=='completed'])==151
    assert [x for x in backend.log if x[0]=='refusal']==[('refusal',34)]
    assert len({x for x in backend.log if x[0]=='completed'})==151
    assert report['native_execution_performed'] is False
    assert report['native_rubric_reproduction']=='NOT_PERFORMED_MOCK_ONLY'
    assert report['qualified_useful_successes']=='UNASSESSED_NOT_COMPUTED' and report['admitted'] is False
    assert report['training_ready_starts']==0
    assert 'SYNTHETIC_PRIVATE_NEVER_OUTPUT' not in json.dumps(report)
    for command in report['commands']:
        assert all(not x['bytes_identical'] for x in command['snapshot_byte_comparisons'])
    q=report['commands'][7]
    assert q['producer_physical_status_reproduced']=='failed' and q['zero_tick_refusals']==1


def test_identity_failure_before_any_world_or_control(mock_plan,tmp_path):
    backend=FakeBackend('identity')
    with pytest.raises(r.ContentError,match='MOCK_IDENTITY_FAILURE'):run(mock_plan,backend,tmp_path)
    assert backend.log==[('identity',),('close',)]
    assert backend.counters()=={'steps':0,'controls':0,'restores':0}


@pytest.mark.parametrize('fault',['counter','observer','portable','geometry','refusal_control','refusal_state',
                                  'tick','snapshot_flag','contract','outcome_fields','arbitrary_grade'])
def test_mock_invariant_failures_failclosed_without_private_values(mock_plan,tmp_path,fault):
    backend=FakeBackend(fault)
    with pytest.raises(r.ContentError) as error:run(mock_plan,backend,tmp_path)
    assert 'SYNTHETIC' not in str(error.value) and 'private_payload' not in str(error.value)
    assert backend.log[-1]==('close',)


@pytest.mark.parametrize('kind',['omit','duplicate','unsafe','continuation','pin_metadata'])
def test_plan_unsupported_or_duplicate_actions_reject(mock_plan,tmp_path,kind):
    command=mock_plan['worlds'][0]['commands'][0]
    if kind=='omit':command['events'].pop()
    elif kind=='duplicate':command['events'][-1]=copy.deepcopy(command['events'][0])
    elif kind=='unsafe':command['events'][0]['kind']='unsafe'
    elif kind=='continuation':mock_plan['worlds'][0]['continuation_parent']='unsupported'
    else:command['qualification']['secret']='SYNTHETIC_NONPUBLIC_PIN'
    with pytest.raises(r.ContentError) as error:run(mock_plan,FakeBackend(),tmp_path)
    assert 'SYNTHETIC_NONPUBLIC_PIN' not in str(error.value)


def test_exact_documented_refusal_bookkeeping_only():
    events=[{'frames':{'path':'x'},'kind':'completed'},{'frames':None,'kind':'rejected_before_motion'}]
    before={'status':'success','checks':{'native_tick_geometry_safe':True}}
    result=r.finish_bookkeeping(before,events)
    assert result=={'status':'failed','checks':{'native_tick_geometry_safe':True,'all_decisions_completed':False},
                    'requested_decisions':2,'executed_decisions':1,'rejected_decisions':1}
    assert before['status']=='success' and 'all_decisions_completed' not in before['checks']
    complete=r.finish_bookkeeping(before,events[:1]);assert complete['status']=='success'


@pytest.fixture
def support_case(tmp_path):
    root=tmp_path/'public';root.mkdir();width=height=4
    header=str({'descr':'<f4','fortran_order':False,'shape':(height,width)}).encode('latin1')
    header+=b' '*((64-(10+len(header)+1)%64)%64)+b'\n'
    depth=root/'depth.npy';depth.write_bytes(b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+struct.pack('<16f',*([.1]*16)))
    distance=struct.unpack('<f',struct.pack('<f',.1))[0]
    wrist=root/'wrist.png';wrist.write_bytes(b'ordinary-public-rgb-fixture')
    destination=[-.25*distance,.25*distance,distance]
    command=put(root/'command-004/command.json',{'destination_world_m':destination})
    put(command.parent/'qualification.json',{'status':'success','closed_historical_fixture':True})
    meta={'frame_id':'observation-007','tick':700,'time_s':.35,'wrist':wrist.name,'wrist_sha256':r.digest(wrist),
          'depth':depth.name,'camera':{'width':width,'height':height,'intrinsic_matrix':[[2,0,2],[0,2,2],[0,0,1]],
          'position_m':[0,0,0],'right':[1,0,0],'up':[0,1,0],'forward':[0,0,1]}}
    mp=put(root/'observation-007.json',meta)
    support={'schema':'lm-selected-rgbd-action-support-v3','source_frame':'observation-007','native_tick':700,'time_s':.35,
        'source_metadata_sha256':r.digest(mp),'source_wrist_sha256':r.digest(wrist),'depth_sha256':r.digest(depth),
        'selected_visible_object_pixel_xy':[1,1],'sample_center_uv_px':[1.5,1.5],
        'selected_visible_object_pixel_depth_m':distance,'frozen_destination_command':{'path':str(command),'sha256':r.digest(command)},
        'destination_minus_selected_surface_world_m':[0,0,0],'destination_projected_uv_px':[1.5,1.5],
        'destination_optical_depth_m':distance,'motor_action_chosen':False,'dynamics_advanced':False,'source_sha256':'1'*64}
    sp=put(root/'support.json',support)
    decision={'observed_frame_id':'observation-007','observed_wrist_sha256':r.digest(wrist),
              'selected_rgbd_support':{'path':sp.name,'sha256':r.digest(sp),'schema':support['schema']},
              'arguments':{'selected_rgbd_support':sp.name}}
    return root,command,meta,support,decision


def call_support(case):
    root,command,meta,support,decision=case
    put(root/'observation-007.json',meta)
    # Deliberately bind current fixture bytes; semantic negatives must be caught too.
    support['source_metadata_sha256']=r.digest(root/'observation-007.json')
    support['depth_sha256']=r.digest(root/meta['depth'])
    put(root/'support.json',support);decision['selected_rgbd_support']['sha256']=r.digest(root/'support.json')
    return r.historical_support(r.Inputs([root]),root,command,decision,700,{'rust_camera_pixel_support.py':'1'*64})


def test_historical_closed_command_public_math_no_live_gate(support_case):
    result=call_support(support_case)
    assert result['historical_public_math']=='VERIFIED_NO_LIVE_GATE_OR_WRITE'
    assert 'destination_minus_selected_surface_world_m' not in json.dumps(result)
    assert 'selected_visible_object_pixel_xy' not in json.dumps(result)


@pytest.mark.parametrize('kind',['stale','center','pixel','depth','delta','projection','command','source','argument','schema','dtype'])
def test_historical_support_negatives(support_case,kind):
    root,command,meta,support,decision=support_case
    if kind=='stale':support['native_tick']=701
    elif kind=='center':support['sample_center_uv_px']=[2.,2.]
    elif kind=='pixel':support['selected_visible_object_pixel_xy']=[5,1]
    elif kind=='depth':support['selected_visible_object_pixel_depth_m']+=.01
    elif kind=='delta':support['destination_minus_selected_surface_world_m'][0]=.01
    elif kind=='projection':support['destination_projected_uv_px'][0]+=.01
    elif kind=='command':support['frozen_destination_command']['sha256']='0'*64
    elif kind=='source':support['source_sha256']='0'*64
    elif kind=='argument':decision['arguments']['selected_rgbd_support']='../outside.json'
    elif kind=='schema':support['schema']='old-v1'
    else:
        depth=root/'depth.npy';depth.write_bytes(depth.read_bytes().replace(b'<f4',b'<i4'))
    with pytest.raises((r.ContentError,ValueError,OSError)):call_support(support_case)


def test_module_import_has_no_heavy_runtime_or_backend_execution():
    result=subprocess.run([sys.executable,'-c',
        "import sys;from so101 import rust_behavior_replay;"
        "assert not any(k in sys.modules for k in ('legophys','mujoco','numpy','torch','so101.rust_behavior_validation','so101.rust_behavior_collection'))"],
        capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    tree=ast.parse(Path(r.__file__).read_text())
    top_imports=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    names=[a.name for n in top_imports if isinstance(n,ast.Import) for a in n.names]
    assert not {'legophys','mujoco','numpy','torch'} & set(names)


def test_fake_backend_cannot_claim_native_evidence(mock_plan,tmp_path):
    backend=FakeBackend();backend.mode='native'
    with pytest.raises(r.ContentError,match='UNTRUSTED_NATIVE_BACKEND_CLAIM'):run(mock_plan,backend,tmp_path)
    assert backend.log==[]


def test_missing_genuine_hold_rejects_but_early_refusal_gets_no_fakehold(mock_plan,tmp_path):
    assert mock_plan['worlds'][1]['commands'][3]['hold_ticks']==0
    mock_plan['worlds'][0]['commands'][1]['hold_ticks']=0
    with pytest.raises(r.ContentError,match='SUSTAINED_VERIFICATION_MISSING'):
        run(mock_plan,FakeBackend(),tmp_path)


def test_changed_source_pin_rejects_before_backend_identity(mock_plan,tmp_path):
    source=Path(mock_plan['input_pins'][0]['path']);source.write_bytes(source.read_bytes()+b' ')
    backend=FakeBackend()
    with pytest.raises(r.ContentError,match='CHANGED_INPUT_PIN'):run(mock_plan,backend,tmp_path)
    assert backend.log==[]


@pytest.mark.parametrize('kind',['version','fortran','shape','nan','trailing','truncated'])
def test_unsupported_npy_formats_failclosed(tmp_path,kind):
    shape=(4,4) if kind!='shape' else (2,8)
    header=str({'descr':'<f4','fortran_order':kind=='fortran','shape':shape}).encode()+b'\n'
    values=[.1]*16
    if kind=='nan':values[5]=float('nan')
    raw=b'\x93NUMPY'+(b'\x03\x00' if kind=='version' else b'\x01\x00')+struct.pack('<H',len(header))+header+struct.pack('<16f',*values)
    if kind=='trailing':raw+=b'extra'
    if kind=='truncated':raw=raw[:-1]
    path=tmp_path/'depth.npy';path.write_bytes(raw)
    with pytest.raises(r.ContentError):r.npy_scalar(path,4,4,1,1)


def test_npy_float64_public_scalar_supported(tmp_path):
    header=str({'descr':'<f8','fortran_order':False,'shape':(2,2)}).encode()+b'\n'
    path=tmp_path/'depth.npy';path.write_bytes(b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+struct.pack('<4d',.1,.2,.3,.4))
    assert r.npy_scalar(path,2,2,1,0)==.2


def test_invalid_source_plan_headers_fail_before_optional_backend(tmp_path,monkeypatch):
    prepared=put(tmp_path/'prepared.json',{'schema':'unsupported','private':'SYNTHETIC_NONPUBLIC'})
    content=put(tmp_path/'content.json',{'schema':'unsupported'})
    def forbidden(*args,**kwargs):raise AssertionError('optional backend invoked')
    monkeypatch.setattr(r.FutureNativeBackend,'__init__',forbidden)
    with pytest.raises(r.ContentError) as error:
        r.build_source_plan(pin(prepared),pin(content),allowed_roots=[tmp_path])
    assert 'SYNTHETIC_NONPUBLIC' not in str(error.value)


@pytest.mark.parametrize('kind',['suffix','rewrite','alias','pin_extension'])
def test_exact_stopped_original_journal_contract_rejects_mutation(tmp_path,kind):
    root=tmp_path/'seed-120';root.mkdir()
    journal=put(root/'teacher-events.jsonl',{'decision_id':1})
    prefix=tmp_path/'immutable-prefix.jsonl';prefix.write_bytes(journal.read_bytes())
    prefix_pin=pin(prefix)
    if kind=='suffix':journal.write_bytes(journal.read_bytes()+b'{"decision_id":2}\n')
    elif kind=='rewrite':put(journal,{'decision_id':999})
    elif kind=='alias':prefix_pin=pin(journal)
    else:prefix_pin['secret']='SYNTHETIC_NONPUBLIC_PIN'
    shared={'qualified_useful_successes':'UNASSESSED_NOT_COMPUTED','admitted':False,'training_ready_starts':0}
    controls=[{'path':'/workspace/lego-data-scale/src/so101/'+name,'bytes':0,'sha256':'1'*64} for name in r.CONTROL_NAMES]
    prepared={**shared,'schema':'rust-lm-batch007-readonly-preparation-plan-v1','source_head':r.SOURCE,
        'limitations':list(r.LIMITATIONS),'integrity_pins':controls,'worlds':[
            {'root':f'seed-{120+i}','ordered_commands':[{}]*4,
             'original_journal_is_mutable_not_pinned':str(journal),
             'immutable_event_prefix':prefix_pin} for i in range(4)]}
    pp=put(tmp_path/'prepared.json',prepared)
    content={**shared,'schema':'rust-lm-batch007-pure-consumer-content-audit-v1','content_integrity':'PASS',
        'preparation_plan':pin(pp),'inherited_preparation_limitations':list(r.LIMITATIONS),
        'input_pins':[],'commands':[{}]*16}
    cp=put(tmp_path/'content.json',content)
    with pytest.raises(r.ContentError) as error:r.build_source_plan(pin(pp),pin(cp),allowed_roots=[tmp_path])
    assert 'SYNTHETIC_NONPUBLIC_PIN' not in str(error.value)
