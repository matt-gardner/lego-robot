"""Pure sample-count/AST tests; no model, renderer, normalization or dynamics."""
import os
from pathlib import Path

import pytest
from so101.teacher_consumer_feasibility import (
    count_samples,prior_action_history_inside,trainer_history,dataset_history_default,teacher_duration_cap,audit,
)


def rows_for(length):
    return [dict(temporal_group=group,window_id=group,split=split,source_index=i,
        scopes={'corrected_constant_hold':{'loss_mask':True}})
        for group,split in [('a','train'),('b','validation')] for i in range(length)]


@pytest.mark.parametrize('horizon',[1,4,8,9,10,50])
def test_guard_and_actual_prior_action_counts_are_distinct(horizon):
    result=count_samples(rows_for(12),4,horizon)
    assert result['unchanged_chunk_allowed']['total']==2*max(0,12-4-horizon+2)
    assert result['all_previous_history_actions_inside_scope']['total']==2*max(0,12-4-horizon+1)


def test_first_history_needs_prior_action_in_same_window_not_other_family():
    rows=rows_for(12)
    assert not prior_action_history_inside(rows,3,4)
    assert prior_action_history_inside(rows,4,4)
    assert not prior_action_history_inside(rows,15,4)  # First history index12; previous index11 is another group.
    assert prior_action_history_inside(rows,16,4)
    rows[0]['scopes']['corrected_constant_hold']['loss_mask']=False
    assert not prior_action_history_inside(rows,4,4)


@pytest.mark.parametrize('length,plain,prior',[(52,0,0),(53,2,0),(54,4,2)])
def test_actual_minimum_window_lengths(length,plain,prior):
    result=count_samples(rows_for(length),4,50)
    assert result['unchanged_chunk_allowed']['total']==plain
    assert result['all_previous_history_actions_inside_scope']['total']==prior


def test_defaults_are_inspected_by_AST_without_importing_model():
    assert trainer_history('config=EntityModelConfig(history_steps=4, depth_input=True)')==4
    assert dataset_history_default('class LiveRustDataset:\n def __init__(self, rows, horizon, history_steps=4): pass\n')==4
    with pytest.raises(ValueError):trainer_history('config=EntityModelConfig()')
    with pytest.raises(ValueError):trainer_history('a=EntityModelConfig(history_steps=4)\nb=EntityModelConfig(history_steps=2)')


def test_motor_cap_does_not_allow_long_single_decision_group():
    source='def act(duration):\n if not .1 <= duration <= 1.5: raise ValueError()\n intervals=max(1,math.ceil(duration*10))\n'
    assert teacher_duration_cap(source)==dict(minimum_decision_s=.1,maximum_decision_s=1.5,recorded_action_rows_per_s=10,maximum_rows_in_one_actual_decision=15)
    result=count_samples(rows_for(15),4,50)
    assert result['unchanged_chunk_allowed']['total']==result['all_previous_history_actions_inside_scope']['total']==0


def test_actual_eligible_population_and_production_counts_when_requested():
    location=os.environ.get('LEGO_CONSUMER_FEASIBILITY_INVENTORY002')
    if not location:pytest.skip('set actual inventory002 for read-only config/source/count audit')
    repo=Path(__file__).resolve().parents[1]
    from so101.teacher_scope_inventory import load
    root=Path(load(location)['source_root']).parent
    candidate=root/'actual-lm-wrist-candidate-v1/revision-003/candidate.json'
    config=Path('/mnt/dockyard/lego-robot-data/hf/hub/models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/config.json')
    report=audit(Path(location),candidate,config,repo)
    assert report['selected_population']['inventory_rows']==576
    assert report['selected_population']['eligible_rows']==24
    assert sorted(report['selected_population']['eligible_windows'].values())==[12,12]
    assert report['selected_population']['endpoint_states']==26
    assert report['policy_config']['chunk_size']==report['policy_config']['n_action_steps']==50
    assert report['observed_history_steps']==4
    assert report['production_counts']['unchanged_chunk_allowed']['total']==0
    assert report['production_counts']['all_previous_history_actions_inside_scope']['total']==0
    assert report['counts_by_horizon']['1']['unchanged_chunk_allowed']['total']==18
    assert report['counts_by_horizon']['8']['unchanged_chunk_allowed']['total']==4
    assert report['counts_by_horizon']['9']['unchanged_chunk_allowed']['total']==2
    assert report['counts_by_horizon']['8']['all_previous_history_actions_inside_scope']['by_split']=={'train':1,'validation':1}
    assert report['counts_by_horizon']['9']['all_previous_history_actions_inside_scope']['total']==0
    assert report['minimum_window_rows_for_one_production_sample']==dict(unchanged_chunk_allowed=53,all_previous_history_actions_inside_scope=54)
    assert report['actual_teacher_limits']['maximum_decision_s']==1.5
    assert report['actual_teacher_limits']['maximum_rows_in_one_actual_decision']==15
    assert report['production_length_exceeds_any_current_single_decision']
    assert report['minimum_separate_bounded_decisions_if_FUTURE_grouping_authorized']==4
    assert all(not entry['initial_measured_state_is_previous_command'] for entry in report['current_window_commands'].values())
    assert all(entry['unique_six_joint_targets']==1 for entry in report['current_window_commands'].values())
    assert not report['model_or_weights_loaded'] and not report['normalization_fit'] and not report['readiness_promoted']
