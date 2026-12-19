"""One predeclared live Rust s1875 stationary-start evaluation after signed segment A. No training/restarts."""
import argparse,hashlib,json,math,os,subprocess,time
from pathlib import Path
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('out',type=Path);p.add_argument('--wait-for-boundary',action='store_true');a=p.parse_args();V=a.run;D=V.parent.parent
    from so101.control_model.dense_tape import read,write,sha,encode
    assert V.name=='original-entity-real-signed-v3-20261219-a';a.out.mkdir(exist_ok=False);protocol=dict(case='I00036-s1875-b131-grasp',checkpoint_rule='terminal verified signed v3 segment A; no selection on score',hold='pile_pick survey w.control(list(w.joints())) once before stepping',hold_ticks=250,dt=.002,state_ticks=[200,217,234,250],policy_intervals=50,seed=1875,policy='first decoded action, clipped to robot range then canonical ff; 30Hz receding horizon; single current wrist RGB; signed command, blind depth',physical_measurements='startup drift; joint/target displacement and arm contact pairs at each interval; no binary success grading')
    write(a.out/'protocol.json',protocol);begin=time.monotonic()
    while True:
        status=read(V/'sync_status.json'); receipt=read(V/'checkpoint_receipt.json'); log=read(V/'training/sft_training.json');last=log['steps'][-1]['step']
        if status['state']=='completed' and receipt['step']==last:break
        if status['state'] not in ('running','completed') or not a.wait_for_boundary or time.monotonic()-begin>4000:raise RuntimeError('No verified clean terminal segment checkpoint: '+str(status))
        time.sleep(10)
    import numpy as np,torch
    from so101.train_entity_sim import EntityModelConfig,SmolVLAPolicy,attach_entity_modules,EntityPolicy
    from so101.experimental_wrist_replay import ReplayWristScene
    from so101.control_model.live_amodal import LiveAmodal
    statepath=V/'verified_dense_states'/(receipt['training_state_sha256']+'.pt');assert sha(statepath)==receipt['training_state_sha256'];saved=torch.load(statepath,map_location='cpu',weights_only=False);assert saved['step']==last
    norm=read(V/'collection/normalization.json'); assert norm==saved['log']['dataset']['normalization']; torch.manual_seed(1875);torch.mps.manual_seed(1875);base=SmolVLAPolicy.from_pretrained(saved['log']['run_config']['pretrained']);config=EntityModelConfig(history_steps=4,depth_input=False,current_rgb_only=True);attach_entity_modules(base,config);params={k:v for k,v in base.named_parameters() if v.requires_grad};assert params.keys()==saved['model'].keys() and len(params)==172
    with torch.no_grad():
        for k,v in params.items():
            value=saved['model'][k];assert v.shape==value.shape;v.data=v.data.to(dtype=value.dtype);v.copy_(value);assert torch.equal(v.detach().cpu(),value)
    del saved,params;actor=EntityPolicy(statepath,'mps',False,loaded_policy=(base.to('mps').eval(),config,norm));assert actor.visual_steps==1 and actor.config.history_steps==4
    packet=D/'outputs/day-20261218/I'/protocol['case'];raw=D/'outputs/validation-next20-20261218/prepared'/read(packet/'manifest.json')['recording_sha256'];robot=D/'outputs/dense-pick/scan/robot-6d84c235.json';limits=np.array([j['range'] for j in read(robot)['joints']]);scene=ReplayWristScene.open(raw,variant='metal_ad_rgb');scene.first_hit_labels=True;g=LiveAmodal(raw,scene);assert scene.phrase=='grasp' and scene.target_index==131
    # Drop recorded pose arrays. All subsequent frame writes originate from the single live world.
    scene._bodies=None;scene._links=None;scene.num_observations=1;script=Path(__file__).with_name('s1875_live_world.py').resolve();helper=Path('/tmp/entity-frozen-case-source-43856695/rust/legophys/grasp/pile_pick');m=read(packet/'manifest.json');prefix='/mnt/dockyard/lego-robot-data/';seed_dir=Path(m['pile']).parent;host_seed=D/seed_dir.relative_to(prefix);docker=['docker','run','--rm','--network','none','--read-only','-i','-e','PYTHONDONTWRITEBYTECODE=1','-e','LP_NUM_THREADS=1','-e','RAYON_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1']
    for src,dst in [(host_seed,seed_dir),(robot,prefix+'outputs/dense-pick/scan/robot-6d84c235.json'),(helper,'/reset-helper'),(packet,'/packet'),(script,'/world.py')]:docker+=['-v',f'{src}:{dst}:ro']
    docker+=['entity-eval-s1875:exact-0.6.18','python','-u','/world.py'];results=dict(protocol=protocol,checkpoint_step=last,checkpoint_sha256=receipt['training_state_sha256'],policy_intervals=[],status='awaiting_startup');write(a.out/'measurement.json',results)
    with subprocess.Popen(docker,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as proc:
        def recv():
            while line:=proc.stdout.readline():
                if line.startswith('{'):return json.loads(line)
            raise RuntimeError(f'world terminated without observation: {proc.poll()}')
        try:
            start=recv();assert start['kind']=='startup';row=start['current'];hist=start['history'];assert [h['tick'] for h in hist]==protocol['state_ticks'];results.update(startup={k:v for k,v in start.items() if k!='current'},status='startup_measured');write(a.out/'measurement.json',results)
            for i in range(50):
                assert hist[-1]['tick']==row['tick'] and all(h['previous_tick']==h['tick']-1 for h in hist);scene._bodies=np.array(row['bodies'])[None];scene._links=np.array(row['links'])[None];scene._index=None
                labels=scene.wrist_labels(0);box,=g.boxes(scene,0,signed=True,allow_missing=True);visible,=labels['command_visibility'];rgb=scene.render_wrist(0);assert rgb.shape==(240,320,3) and np.isfinite(rgb).all();actor.images.clear();actor.images.append(rgb);actor.states.clear();actor.actions.clear()
                for h in hist:actor.states.append(encode(h['q'],limits));actor.actions.append(encode(h['previous_applied'],limits))
                sim=SimpleNamespace(target_oriented_box=lambda _:list(box if box is not None else (0.,)*5)+[visible],entity_camera_depth=lambda _:(0.,False));actions,*_=actor.predict_command(sim,'grasp',[('command-role','object')]);assert actions.shape==(50,6) and np.isfinite(actions).all();requested=actions[0];rad=np.deg2rad(requested.astype(float));rad[5]=limits[5,0]+(limits[5,1]-limits[5,0])*requested[5]/100;clipped=np.clip(rad,limits[:,0],limits[:,1]);req=dict(i=i,from_tick=row['tick'],request_rad=clipped.tolist());proc.stdin.write(json.dumps(req)+'\n');proc.stdin.flush();res=recv();assert res['kind']=='policy' and res['from_tick']==row['tick'] and res['i']==i;after=res['current'];movement=np.array(after['q'])-row['q'];result=dict(**req,to_tick=after['tick'],encoded_first_action=requested.tolist(),joint_range_clipped=bool(np.any(clipped!=rad)),applied_after_ff_rad=after['previous_applied'],measured_q_before=row['q'],measured_q_after=after['q'],measured_joint_delta_rad=movement.tolist(),target_xyz_before=row['target_xyz'],target_xyz_after=after['target_xyz'],arm_contact_pairs=after['contacts'],current_geometry_known=box is not None,current_first_hit_visibility=visible,rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest());results['policy_intervals'].append(result);results['status']='executing';write(a.out/'measurement.json',results);row=after;hist=hist[1:]+[{k:after[k] for k in ('q','previous_applied','previous_tick','tick')}]
            proc.stdin.close();assert proc.wait(timeout=60)==0;results.update(status='bounded_horizon_completed',target_displacement_m=(np.array(row['target_xyz'])-np.array(start['current']['target_xyz'])).tolist(),binary_grasp_success=None);write(a.out/'measurement.json',results);print(results['status'],len(results['policy_intervals']),results['target_displacement_m'],flush=True)
        finally:
            if proc.poll() is None:proc.stdin.close();proc.wait(timeout=60)
if __name__=='__main__':main()
