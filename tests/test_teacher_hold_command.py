"""A semantic hold must be constant at every actual tick, not an encoder ramp."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from so101.rust_camera_teacher import _interval_command


def test_hold_is_exact_six_target_constancy_and_movement_remains_explicit():
    measured=np.array([.01,.02,.03,.04,.05,.06])
    command=np.array([-.1,-.2,-.3,-.4,-.5,-.6])
    for fraction in np.linspace(0,1,25):
        assert np.array_equal(_interval_command('hold',measured,command,fraction),command)
    assert np.array_equal(_interval_command('cartesian_delta',measured,command,0.),measured)
    assert np.allclose(_interval_command('cartesian_delta',measured,command,1.),command,rtol=0.,atol=1e-15)
    assert np.allclose(_interval_command('cartesian_delta',measured,command,.5),(measured+command)/2)
    result=_interval_command('hold',measured,command,.5);result[0]=99
    assert command[0]==-.1  # No mutable alias to the previous controller command.


def test_hold_execution_target_constancy_and_every_tick_observer_coverage(tmp_path,monkeypatch):
    import mujoco as mj
    import so101.rust_camera_teacher as teacher
    from so101.rust_demonstrations import digest
    previous=np.array([.1,.2,.3,.4,.5,-.1])
    measured=previous+np.array([.001,-.002,.003,-.004,.005,.01])
    class World:
        dt=.0005
        tick=0
        configured=False
        step_commands=[]
        controls=[]
        @property
        def time(self):return self.tick*self.dt
        def joints(self):return measured.tolist()
        def control(self,targets):self.command=np.array(targets);self.controls.append(self.command.copy())
        def configure_settlement(self,window,budget):
            assert window==1. and budget==.0001
            self.configured=True
        def step(self,count):
            assert count==1 and self.configured
            assert np.array_equal(self.command,previous)
            self.step_commands.append(self.command.copy());self.tick+=1
        def poses(self):return [[0.,0.,.01,1.,0.,0.,0.]]
        def arm_poses(self):return [[0.,0.,0.,1.,0.,0.,0.]]*6
        def save(self):return b'LEGOPHYS\x00\x04synthetic-fixture-not-a-dataset'
        def settlement(self):return {'settled':True,'synthetic_test_fixture':True}
    world=World();data=SimpleNamespace(qpos=np.zeros(6));model=SimpleNamespace()
    image=tmp_path/'observed.png';image.write_bytes(b'synthetic test image only, not a teacher observation')
    (tmp_path/'observation-001.json').write_text(json.dumps({'wrist':image.name,'wrist_sha256':digest(image)}))
    earlier=tmp_path/'earlier.jsonl';earlier.write_text(json.dumps({'action':{'joint_targets_rad':previous.tolist()}})+'\n')
    event={'status':'completed','frames':earlier.name}
    (tmp_path/'teacher-events.jsonl').write_text(json.dumps(event)+'\n')
    scene={'mapping':{'body_ids':[1]},'target_body_id':1,'decision_limit':4}
    monkeypatch.setattr(teacher,'_load',lambda root:(scene,[event],world,model,data))
    monkeypatch.setattr(mj,'mj_kinematics',lambda *a:None)
    monkeypatch.setattr(mj,'mj_fwdPosition',lambda *a:None)
    monkeypatch.setattr('so101.robot_table_clearance.robot_table_clearance',lambda *a:{'minimum_clearance_m':.01})
    monkeypatch.setattr(teacher,'capture_state',lambda w:{'tick':w.tick,'time_s':w.time})
    diagnostics_calls=[]
    def diagnostics(w,target):
        diagnostics_calls.append(w.tick)
        return {'target_body_id':target,'jaw_loads_n':[0.,0.], 'max_overlap_m':0.,'max_static_overlap_m':0.}
    monkeypatch.setattr(teacher,'diagnostics',diagnostics)
    monkeypatch.setattr(teacher,'observe',lambda *a:{'frame_id':'observation-002','wrist':'unused.png','overview':'unused.png'})
    monkeypatch.setattr(teacher,'observe_side',lambda *a:{'image':'unused-side.png'})
    result=teacher.act(tmp_path,'observation-001','hold',{'duration_s':1.2},'Synthetic unit fixture, not an actual LM decision')
    assert result['status']=='completed'
    assert world.tick==2400 and len(world.controls)==12 and len(world.step_commands)==2400
    assert diagnostics_calls==list(range(1,2401))
    rows=[json.loads(line) for line in (tmp_path/'decision-002/frames.jsonl').read_text().splitlines()]
    assert len(rows)==12
    assert all(row['action']['joint_targets_rad']==previous.tolist() for row in rows)
    assert all(len(row['diagnostics']['tick_evidence'])==200 for row in rows)
    assert all(point['native_command_input_rad']==previous.tolist()
               for row in rows for point in row['diagnostics']['tick_evidence'])


def test_offline_hold_comparison_evidence_when_requested():
    import os
    location=os.environ.get('LEGO_TEACHER_HOLD_AUDIT')
    if not location:pytest.skip('set LEGO_TEACHER_HOLD_AUDIT for the pinned offline causal comparison')
    from so101.rust_demonstrations import digest
    root=Path(location);report=json.loads((root/'comparison.json').read_text())
    assert len(report['cases'])==2
    for case in report['cases']:
        recorded=case['variants']['recorded_ramp'];constant=case['variants']['constant_previous_command_counterfactual']
        assert recorded['observer']['settled'] is False
        assert constant['observer']['settled'] is True
        assert max(recorded['command_range_rad'])>1e-4
        assert constant['command_range_rad']==[0.]*6
        for variant in (recorded,constant):
            trace=variant['trace'];assert trace['samples']==2001
            assert digest(root/trace['path'])==trace['sha256']
        assert case['original_grades_changed'] is False
        assert case['counterfactual_is_teacher_data'] is False
