import numpy as np
import pytest
from so101.control_model.dense_tape import starts,encode
from so101.robot_sim import BeamSimulation
from types import SimpleNamespace

def test_original_controller_units_no_new_scale():
    limits=np.asarray([[-2.,2.]]*5+[[-.174533,1.7453292]])
    vals=np.random.default_rng(42).uniform(limits[:,0],limits[:,1],size=(31,6));sim=SimpleNamespace(limits=limits)
    np.testing.assert_array_equal(encode(vals,limits),np.stack([BeamSimulation.encode(sim,x) for x in vals]));np.testing.assert_equal(encode(limits[:,0],limits)[-1],0);np.testing.assert_equal(encode(limits[:,1],limits)[-1],100)

def test_next_pose_labels_and_no_previous_action_at_zero():
    rows=[dict(prior_valid=i!=0) for i in range(60)]; assert starts(rows,4,50)==list(range(4,10)); assert starts(rows[:50],4,50)==[]; assert starts(rows[1:55],4,50)==[3]
    for i in starts(rows,4,50): assert all(row['prior_valid'] for row in rows[i-3:i+1]) and i+50<len(rows)
