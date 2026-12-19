import copy
import pytest
from so101.control_model.dense_resume import check_dense_resume, versioned_dense_inputs
from so101.control_model.dense_tape import sha, write


def test_exact_phase_can_continue_but_not_legacy_state_or_model_import(tmp_path):
    p=tmp_path;norm={k:([1.]*6 if k.endswith('std') else [0.]*6) for k in ('action_mean','action_std','state_mean','state_std')}
    for k,obj in [('collection',{'decision_sha256':'test'}),('split',{'training':{},'validation':[]}),('normalization',norm),('qualification',{'kind':'test'})]:write(p/(k+'.json'),obj)
    write(p/'staging-receipt.json',{**{k+'_sha256':sha(p/(k+'.json')) for k in ('collection','split','normalization')},'validation_rows_used_in_fit':0})
    def inputs():return versioned_dense_inputs(p,p/'split.json',p/'qualification.json')
    identity,actual=inputs();state={'log':{'run_config':{'dense_data_identity':identity},'dataset':{'normalization':norm}}}
    check_dense_resume(identity,actual,None,None);check_dense_resume(identity,actual,state,None)
    for old in ({'step':25}, {'log':{'run_config':{},'dataset':{'normalization':norm}}}):
        with pytest.raises(ValueError):check_dense_resume(identity,actual,old,None)
    bad=copy.deepcopy(state);bad['log']['dataset']['normalization']['state_mean'][0]=3.
    with pytest.raises(ValueError):check_dense_resume(identity,actual,bad,None)
    with pytest.raises(ValueError):check_dense_resume(identity,actual,None,p/'model')
    with pytest.raises(ValueError):check_dense_resume(None,None,state,None)
    write(p/'qualification.json',{'kind':'changed'});changed,_=inputs()
    with pytest.raises(ValueError):check_dense_resume(changed,actual,state,None)
    write(p/'split.json',{'changed':True})
    with pytest.raises(ValueError):inputs()
