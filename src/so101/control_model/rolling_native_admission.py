"""Identity of a training run's dataset, and checked continuation onto a newer view."""
from .files import read, sha
from .rolling_resident import digest, require


def identity(view):
    """The dataset facts an optimizer lineage may never change: evaluation set and scaler."""
    return {'version': 'sft-view-v1', 'held_sha256': view.held_digest,
            'normalization_sha256': digest(view.report['normalization'])}


def transition(state, current, view, checkpoint_path, lineage):
    log=state['log'];cfg=log['run_config'];dataset=current['run_config']['dense_data_identity'];prior=cfg['dense_data_identity'];n=state['step'];receipt=read(lineage);replaces=view.report['replaces']
    require(sha(checkpoint_path)==receipt['training_state_sha256'] and n==receipt['step']==log['steps'][-1]['step'] and prior==receipt['dense_data_identity'],'unverified optimizer parent')
    require(state['optimizer']['state'] and all(int(v['step'])==n for v in state['optimizer']['state'].values()) and log['pile_consumed_cursor']==sum(x['batch_size'] for x in log['steps']),'optimizer/cursor mismatch')
    # A run started before the view existed continues only from the exact dataset it replaced.
    before=prior==replaces['identity']
    if before:cfg.pop('pile_sampler',None)  # Fixed-schedule bookkeeping; the resident sampler never reads it.
    require(prior==dataset or before,'unsupported lineage')
    require(cfg['validation_sources']==(replaces['validation_sources'] if before else current['run_config']['validation_sources']) and log['dataset']['normalization']==current['dataset']['normalization'],'evaluation/scaler changed')
    if 'pretrained' in cfg and 'pretrained' in current['run_config']:
        from .modeling_entity_smolvla import portable_base
        if portable_base(cfg['pretrained'])==portable_base(current['run_config']['pretrained']):cfg['pretrained']=current['run_config']['pretrained']  # The same base model in another folder.
    changed={k:{'from':cfg.get(k),'to':v} for k,v in current['run_config'].items() if cfg.get(k)!=v}
    require(set(changed)<={'collection','output','validation_split','validation_sources','collection_sources_sha256','training_state','dense_data_identity','steps','validation_interval','off_path','box_to_base','depth_beta','depth_weight','hide_past','corrections','corrections_batch','corrections_weight','corrections_groups','corrections_closing','corrections_at_decision','corrections_turned','corrections_newest','corrections_reserved','corrections_instead','learning_rate_fall','rate_hold','average_last','image_layers','image_rate','image_warmup','picture_path','mask_weight','mask_to_base','mask_rate','mask_far','mask_to_images','micro_batch_size','same_state','seen_command','goal_mask_weight','blind_grasps'},'non-data configuration changed: '+str(changed.keys()))
    log.setdefault('rolling_transitions',[]).append(dict(step=n,cursor=log['pile_consumed_cursor'],checkpoint=receipt['training_state_sha256'],changes=changed));cfg.update({k:v['to'] for k,v in changed.items()});log['dataset']=current['dataset']
