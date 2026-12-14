"""Read-only actual-HOLD consumer feasibility; no models, stats fitting or changes.

Counts unchanged chunk_allowed separately from the real dataset's prior-action
history dependency, with no bootstrap/padding/outside-scope borrowing.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path

from so101.teacher_scope_inventory import CORRECTED,chunk_allowed,load,digest,tape
from so101.teacher_scope_inventory_v2 import validate_extension

INVENTORY_SHA='bc4fb7f5fdb410299a756b60110eb3b4bc68d54d1983731d30a29c0ded2f7082'
CANDIDATE_SHA='1f84b45efac38954a660c0b528439f77d806f71ac6aa3bb8a5368d90df9e0462'
CONFIG_SHA='650584b56c104720f7a3c91d1ec6bec9e8de8ac11e60c92ba2fa82d93eda147d'
TRAINER_SHA='33f797f685e0c09a98806a610c64b67ca4d4b19405ce14d37f70233673e571ec'


def require_hash(path,expected):
    if digest(path)!=expected:raise ValueError(f'Pinned source mismatch: {path}')


def added_source(patch,name):
    section=Path(patch).read_text().split(f'diff --git a/{name} b/{name}\n',1)[1].split('\ndiff --git ',1)[0]
    return '\n'.join(line[1:] for line in section.splitlines() if line.startswith('+') and not line.startswith('+++'))+'\n'


def prior_action_history_inside(rows,start,history):
    """Extra dependency, NOT a change to inventory chunk_allowed semantics."""
    first=start-history+1
    if first<1:return False
    group=rows[start]['temporal_group']
    return all(rows[i-1]['temporal_group']==group and rows[i-1]['scopes'][CORRECTED]['loss_mask'] is True
               for i in range(first,start+1))


def count_samples(rows,history,horizon):
    plain=[];with_prior=[]
    for i,row in enumerate(rows):
        if chunk_allowed(rows,i,history,horizon):
            info=dict(inventory_position=i,window_id=row['window_id'],split=row['split'],source_index=row['source_index'],
                history_source_indices=[r['source_index'] for r in rows[i-history+1:i+1]],
                target_source_indices=[r['source_index'] for r in rows[i:i+horizon]])
            plain.append(info)
            if prior_action_history_inside(rows,i,history):with_prior.append(info)
    def summary(items):
        return dict(total=len(items),by_split={s:sum(r['split']==s for r in items) for s in ('train','validation')},starts=items)
    return dict(history_steps=history,action_horizon=horizon,
        unchanged_chunk_allowed=summary(plain),all_previous_history_actions_inside_scope=summary(with_prior))


def trainer_history(source):
    values=[]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='EntityModelConfig':
            values.extend(ast.literal_eval(k.value) for k in node.keywords if k.arg=='history_steps')
    if len(values)!=1 or type(values[0]) is not int or values[0]<1:raise ValueError('Ambiguous/nonliteral trainer history')
    return values[0]


def dataset_history_default(source):
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='LiveRustDataset')
    init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    names=[a.arg for a in init.args.args];defaults=dict(zip(names[-len(init.args.defaults):],init.args.defaults))
    value=ast.literal_eval(defaults['history_steps'])
    if type(value) is not int or value<1:raise ValueError('Invalid history default')
    return value


def teacher_duration_cap(source):
    tree=ast.parse(source)
    bounds=[];rates=[]
    for node in ast.walk(tree):
        if (isinstance(node,ast.Compare) and isinstance(node.left,ast.Constant)
                and len(node.comparators)==2 and isinstance(node.comparators[0],ast.Name)
                and node.comparators[0].id=='duration' and isinstance(node.comparators[1],ast.Constant)
                and all(isinstance(op,ast.LtE) for op in node.ops)):
            bounds.append((node.left.value,node.comparators[1].value))
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='intervals' for t in node.targets):
            for call in ast.walk(node.value):
                if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='ceil':
                    product=call.args[0]
                    if isinstance(product,ast.BinOp) and isinstance(product.left,ast.Name) and product.left.id=='duration' and isinstance(product.right,ast.Constant):rates.append(product.right.value)
    if len(bounds)!=1 or len(rates)!=1:raise ValueError('Ambiguous actual teacher duration/cadence cap')
    minimum,maximum=bounds[0];rate=rates[0]
    return dict(minimum_decision_s=minimum,maximum_decision_s=maximum,recorded_action_rows_per_s=rate,
        maximum_rows_in_one_actual_decision=math.ceil(maximum*rate))


def audit(inventory_path,candidate_path,config_path,repo):
    inventory_path,candidate_path,config_path,repo=map(Path,(inventory_path,candidate_path,config_path,repo))
    for path,pin in [(inventory_path,INVENTORY_SHA),(candidate_path,CANDIDATE_SHA),(config_path,CONFIG_SHA)]:require_hash(path,pin)
    inventory=load(inventory_path);parent=load(inventory['parent_inventory']['path']);validate_extension(inventory,parent)
    candidate=load(candidate_path);config=load(config_path)
    if candidate['scope_inventory']['sha256']!=INVENTORY_SHA:raise ValueError('Candidate source mismatch')
    outputs=Path(inventory['source_root']).parent.parent
    old=outputs/'rust-hold-wrist-sft-v1-20261213-222457';snapshot=old/'runtime_source_snapshot';patch=old/'wrist-385ce49.patch'
    trainer=added_source(patch,'scripts/train_rust_hold_imitation.py')
    if hashlib.sha256(trainer.encode()).hexdigest()!=TRAINER_SHA:raise ValueError('Published current HOLD trainer changed')
    history=trainer_history(trainer);live=repo/'src/so101/control_model/live_rust_input.py'
    if dataset_history_default(live.read_text())!=history:raise ValueError('Entity/dataset history mismatch')
    horizon=config['chunk_size']
    if type(horizon) is not int or horizon<1:raise ValueError('Invalid actual policy chunk_size')
    calls=[n for n in ast.walk(ast.parse(trainer)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='WristHoldDataset']
    expressions=[ast.unparse(n.args[4]) for n in calls]
    if expressions!=['policy.config.chunk_size','policy.config.chunk_size']:raise ValueError('Dataset horizon wiring changed')
    current=outputs/'current-smolvla-source-v1/lerobot'
    model=outputs/'rust-new2env-sft-data-diagnostic-v1/runtime_verified_source/src/so101/control_model/modeling_entity_smolvla.py'
    require_hash(model,'538178f910fbcb917c29f0492ce21ae658fb42269bbe5ead04e6674f0f7e013f')
    require_hash(current/'configuration_smolvla.py','2fb637cb428fa2fdf1d114646dcffaf4728216bfe5b7039d5d0cac4857ffc4e0')
    require_hash(current/'modeling_smolvla.py','37b1d56f37510732a087cf5c32c05cd15d6234201a3f002f108ec4c53438cc7d')
    if 'att_masks += [1] * self.config.chunk_size' not in (current/'modeling_smolvla.py').read_text():
        raise ValueError('Suffix attention-mask dependency changed; reinspect before claiming shorter compatibility')
    rows=inventory['rows'];eligible=[r for r in rows if r['scopes'][CORRECTED]['loss_mask']];groups={}
    for row in eligible:groups.setdefault(row['window_id'],[]).append(row)
    if set(groups)!=set(candidate['windows']):raise ValueError('Selected population mismatch')
    reader_patch=outputs/'rust-state-reader-v1-handoff/reader-d3e8982.patch'
    reader=added_source(reader_patch,'src/so101/rust_state_dataset.py')
    reader_sha=hashlib.sha256(reader.encode()).hexdigest()
    if reader_sha!='c613b3c4e3e7ced90371b99bfd63128a4a31b93d53fce29bedcc0d18d4bc04b1':raise ValueError('Published physical reader changed')
    teacher=repo/'src/so101/rust_camera_teacher.py';cap=teacher_duration_cap(teacher.read_text())
    sources=[teacher,reader_patch,patch,snapshot/'rust_hold_input.py',snapshot/'rust_wrist_dataset.py',snapshot/'rust_wrist_bridge.py',
        live,repo/'src/so101/control_model/simulation_dataset.py',model,current/'configuration_smolvla.py',current/'modeling_smolvla.py',
        repo/'src/so101/train_entity_sim.py',repo/'src/so101/robot_sim.py',repo/'src/so101/pathtrace_recordings.py',
        repo/'src/so101/teacher_scope_inventory.py',repo/'src/so101/teacher_scope_inventory_v2.py',config_path]
    results={str(h):count_samples(rows,history,h) for h in sorted(set(range(1,13))|{horizon})}
    commands={}
    for key,selected in groups.items():
        source=tape(Path(inventory['source_root'])/selected[0]['segment']/'full-actual-frames.jsonl')
        raw=[source[r['source_index']]['action']['joint_targets_rad'] for r in selected];state=source[selected[0]['source_index']]['pre']['joint_positions_rad']
        commands[key]=dict(candidate_intervals=len(raw),unique_six_joint_targets=len({tuple(v) for v in raw}),
            first_absolute_target_rad=raw[0],initial_measured_q_rad=state,initial_measured_state_is_previous_command=state==raw[0],
            note='Raw source inspection, no normalization/encoding fit. Initial measured state is NOT the prior command; no bootstrap or outside lift borrowing authorized')
    result=dict(schema='actual-hold-readonly-consumer-feasibility-v1',
        inventory=dict(path=str(inventory_path),sha256=INVENTORY_SHA),candidate=dict(path=str(candidate_path),sha256=CANDIDATE_SHA),
        policy_config=dict(path=str(config_path),sha256=CONFIG_SHA,chunk_size=horizon,n_action_steps=config['n_action_steps'],
            n_obs_steps=config['n_obs_steps'],max_state_dim=config['max_state_dim'],max_action_dim=config['max_action_dim'],
            resize_imgs_with_padding=config['resize_imgs_with_padding'],normalization_mapping=config['normalization_mapping'],delta_aloha=config['use_delta_joint_actions_aloha']),
        published_HOLD_trainer_source_sha256=TRAINER_SHA,published_RustStateCorpus_source_sha256=reader_sha,
        observed_history_steps=history,dataset_horizon_expressions=expressions,
        selected_population=dict(inventory_rows=len(rows),eligible_rows=len(eligible),eligible_windows={key:len(part) for key,part in groups.items()},
            endpoint_states=sum(len(w['labels']) for w in candidate['windows'].values()),no_episode_or_family_concatenation=True),
        counts_by_horizon=results,production_counts=results[str(horizon)],
        minimum_window_rows_for_one_production_sample=dict(unchanged_chunk_allowed=history+horizon-1,
            all_previous_history_actions_inside_scope=history+horizon),
        actual_teacher_limits=cap,
        production_length_exceeds_any_current_single_decision=(history+horizon>cap['maximum_rows_in_one_actual_decision']),
        minimum_separate_bounded_decisions_if_FUTURE_grouping_authorized=math.ceil((history+horizon)/cap['maximum_rows_in_one_actual_decision']),
        motor_and_temporal_policy_note='Current maximum15rows/group cannot supply54rows. FUTURE evidence-backed continuous constant-HOLD grouping across inspected bounded decisions would be a separate versioned scope decision; not implemented/authorized or applied to historical windows. Motor limit unchanged.',
        shorter_horizon_model_status='DATA-compatible counterfactual only: embed_suffix attention mask uses config.chunk_size; merely passing H8 with config50 mismatches mask length. Would require separately authorized matching chunk_size/n_action_steps settings and model preflight, not run here.',
        current_window_commands=commands,source_file_sha256={str(path):digest(path) for path in sources},
        count_rule='Enumerate ALL576starts; existing chunk_allowed mask+same-group for history/action targets. Separate stricter condition includes preceding action for every history-state, no synthesized initializer.',
        model_or_weights_loaded=False,normalization_fit=False,settings_or_horizon_changed=False,source_masks_or_grades_changed=False,
        new_labels_or_padding_added=False,rendering=False,dynamics=False,successful_training_path_claimed=False,readiness_promoted=False)
    for path,pin in [(inventory_path,INVENTORY_SHA),(candidate_path,CANDIDATE_SHA),(config_path,CONFIG_SHA)]:require_hash(path,pin)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('inventory','candidate','config','repo','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();value=audit(args.inventory,args.candidate,args.config,args.repo)
    text=json.dumps(value,indent=2,allow_nan=False)+'\n';args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists() and args.output.read_text()!=text:raise FileExistsError('Refuse to replace differing audit')
    if not args.output.exists():args.output.write_text(text);args.output.chmod(0o644)
    print(json.dumps(dict(output=str(args.output),sha256=digest(args.output),history=value['observed_history_steps'],
        horizon=value['policy_config']['chunk_size'],production=value['production_counts'],
        diagnostic_h8=value['counts_by_horizon']['8'],diagnostic_h9=value['counts_by_horizon']['9']),indent=2))


if __name__=='__main__':main()
