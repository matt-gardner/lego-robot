"""NEW capacity workload: two Rust workers, actual actorB2 and SFTB4.

Only dispatch changes between serial/parallel; one main-thread model/renderer.
Benchmark-only temporal scripted targets, not qualified teacher training or RL.
Launch ONLY through persistent sync_gpu_dashboard.py --local --launch-command.
"""
from __future__ import annotations
import time
ENTRY = time.perf_counter()
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
from torch.utils.data import default_collate

import assess_rust_worker_overlap as protocol
import train_rust_online as trainer
from so101.cloud_checkpoint import atomic_json
from so101.control_model.live_rust_input import tensor_hash, verify_consumed_images, observe_entity_forward
from so101.control_model.rust_online import RustOnlineLoop, RetainedLiftGrade, OnlineTeacherDataset
from so101.pathtrace_pile import DEFAULT_PROFILE
from so101.robot_sim import BeamSimulation

ROOT = Path(__file__).resolve().parents[1]
NATIVE_STAGE_NAMES = ('broad_setup_nonpair_pile', 'pile_narrow_rows', 'arm_prepare', 'solver',
                      'joint_projection', 'arm_geometry_projection', 'residual_integration_pile_projection')


class Record:
    def __init__(self):
        self.start = time.perf_counter()
        self.events, self.stack, self.gpu = [], [], []
        self.barrier = 0

    @contextmanager
    def stage(self, name):
        start = time.perf_counter()
        parent = self.stack[-1] if self.stack else None
        self.stack.append(name)
        try:
            yield
        finally:
            self.stack.pop()
            self.events.append(dict(stage=name, parent=parent, barrier=self.barrier,
                               start_s=start-self.start, wall_s=time.perf_counter()-start))

    def wrap(self, name, function):
        def measured(*args, **kwargs):
            with self.stage(name):
                return function(*args, **kwargs)
        return measured


class Workers:
    def __init__(self, fixtures, output, record):
        self.processes, self.errors, self.ready, self.record = [], [], [], record
        self.roundtrips = []
        try:
            for i, fixture in enumerate(fixtures):
                error = (output/f'worker{i}.stderr').open('wb')
                self.errors.append(error)
                process = subprocess.Popen([sys.executable, str(ROOT/'scripts/native_training_worker.py')],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error, bufsize=0,
                    cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED='1'))
                self.processes.append(process)
                protocol.send(process.stdin, fixture)
            for i, process in enumerate(self.processes):
                value, frame = protocol.receive(process.stdout)
                assert value['identity'] == dict(package_version='0.4.0', native_sha256=protocol.PINNED_NATIVE)
                self.ready.append(dict(value=value, frame=frame))
        except BaseException:
            self.close()
            raise

    def step(self, commands, index, mode):
        responses, details = {}, {}
        def dispatch(i):
            details[i] = dict(request=protocol.send(self.processes[i].stdin, dict(index=index, command=commands[i])))
        def collect(i):
            response, frame = protocol.receive(self.processes[i].stdout)
            telemetry, extra = protocol.receive(self.processes[i].stdout)
            assert response['env_id'] == i and response['index'] == index
            responses[i] = response
            details[i].update(response=frame, telemetry=telemetry, telemetry_frame=extra)
        start = time.perf_counter()
        if mode == 'parallel':
            for i in range(2): dispatch(i)
            for i in range(2): collect(i)
        else:
            for i in range(2):
                dispatch(i)
                collect(i)
        elapsed = time.perf_counter()-start
        self.roundtrips.append(dict(barrier=index+1, wall_s=elapsed, workers=details))
        return [responses[i] for i in range(2)]

    def proof(self):
        for process in self.processes:
            protocol.send(process.stdin, {'proof': True})
        return [protocol.receive(process.stdout)[0] for process in self.processes]

    def close(self):
        for process in self.processes:
            if process.poll() is None:
                try:
                    protocol.send(process.stdin, {'stop': True})
                    process.wait(timeout=5)
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait(timeout=5)
            for stream in (process.stdin, process.stdout):
                if stream: stream.close()
        for error in self.errors:
            error.close()


class StateView:
    """Immutable returned native DTO interface; cannot control or step physics."""
    def __init__(self, ready):
        self.mapping_value, self.value = ready['mapping'], ready['state']

    def mapping(self): return self.mapping_value
    def joints(self): return self.value['joints']
    def poses(self): return self.value['poses']
    def arm_poses(self): return self.value['arm_poses']
    @property
    def tick(self): return self.value['tick']
    @property
    def time(self): return self.value['time']
    @property
    def dt(self): return self.value['dt']


class WorkerLoop(RustOnlineLoop):
    def __init__(self, ready, sim, names, renderer, ticks, target, fps):
        self.world, self.sim, self.names, self.renderer = StateView(ready), sim, list(names), renderer
        self.ticks, self.target, self.fps = ticks, target, fps
        assert ticks == 200 and fps == 10 and self.world.dt == .0005
        self.identity, self.snapshot_sha256 = ready['identity'], ready['snapshot_sha256']
        self.initial_poses = np.asarray(self.world.poses()).copy()
        self.grade = RetainedLiftGrade(names, self.initial_poses, target, fps, self.world.mapping()['body_ids'])
        self.observations, self.transitions, self.pixels = [], [], None

    def prepare(self, encoded):
        assert self.observations[-1]['tick'] == self.world.tick
        goal, correction = self.sim.bounded_policy_action(encoded)
        row = dict(pre_state_id=self.observations[-1]['state_id'], pre_tick=self.world.tick,
            raw_policy_action_encoded=np.asarray(encoded).tolist(), joint_targets_rad=goal.tolist(),
            executed_action=self.sim.encode(goal).tolist(), boundary_correction=correction,
            per_joint_boundary_correction_encoded=(encoded-self.sim.encode(goal)).tolist(),
            measured_pre_state_encoded=self.state().tolist())
        return dict(pre_tick=self.world.tick, ticks=self.ticks, joint_targets_rad=goal.tolist()), row

    def finish(self, row, response):
        assert response['state']['tick'] == row['pre_tick']+self.ticks
        assert response['native_sha256'] == self.identity['native_sha256']
        self.world.value = response['state']
        value = self.grade.update(self.world.poses(), response['state']['current_arm_contacts'])
        assert value == response['grade']
        row.update(post_tick=self.world.tick, measured_post_joints_rad=self.world.joints(),
            measured_post_state_encoded=self.state().tolist(), grade=value,
            cold_post_arm_contacts=response['state']['current_arm_contacts'],
            state_dto_sha256=protocol.sha(response['state']),
            history_dto_sha256=protocol.sha(response['history']),
            native_profile_delta_s=list(response['native_profile_delta_s']),
            native_stage_delta_s=dict(zip(NATIVE_STAGE_NAMES, response['native_profile_delta_s'], strict=True)))
        self.transitions.append(row)
        return row


def combine_actor_inputs(per_env):
    """Preserve every argument/history slot; concatenate only actor batch axis."""
    result = []
    for values in zip(*per_env, strict=True):
        if isinstance(values[0], list):
            result.append([torch.cat(pair, dim=0) for pair in zip(*values, strict=True)])
        else:
            result.append(torch.cat(values, dim=0))
    return tuple(result)


def fresh_actor_noise(policy, device):
    return policy.model.sample_noise((2, policy.config.chunk_size,
                                      policy.config.max_action_dim), device)


def actor(policy, controllers, loops, recorder, output, first):
    with recorder.stage('actor_input_history_labels_transfer_tokenize'):
        per_env = []
        evidence = []
        for env_id, (controller, loop) in enumerate(zip(controllers, loops, strict=True)):
            indices = np.arange(len(loop.observations)-4, len(loop.observations)).clip(0)
            hashes = [hashlib.sha256(image.tobytes()).hexdigest() for image in controller.images]
            assert hashes == [loop.observations[i]['image_u8_sha256'] for i in indices]
            expected_actions = [np.asarray(loop.observations[0]['state']) if i == 0 else
                                np.asarray(loop.transitions[i-1]['executed_action'], dtype=np.float32) for i in indices]
            np.testing.assert_array_equal(np.asarray(controller.actions), np.asarray(expected_actions))
            np.testing.assert_array_equal(np.asarray(controller.states), np.asarray([loop.observations[i]['state'] for i in indices]))
            inputs = controller.command_inputs(loop, 'grasp', [(loop.target, 'object')])
            per_env.append(inputs)
            evidence.append(dict(env_id=env_id, history_image_u8_sha256=hashes,
                history_action_encoded=[a.tolist() for a in controller.actions],
                actual_prepared_image_sha256=[tensor_hash(image) for image in inputs[0]]))
        inputs = combine_actor_inputs(per_env)
        assert inputs[4].shape[0] == 2
        for h, image in enumerate(inputs[0]):
            assert torch.equal(image[0:1], per_env[0][0][h]) and torch.equal(image[1:2], per_env[1][0][h])
        # Production controllers default to fresh per-call noise (action_noise
        # is None), so sample once for the real B2 call, not from nonexistent
        # persistent per-env tensors. The parity proof reuses only this call's noise.
        noise = fresh_actor_noise(policy, inputs[4].device)
        prepared = [tensor_hash(image) for image in inputs[0]]
    called = {}
    original = policy.model.sample_actions_entity
    def observed(*values, **kwargs):
        called['images'] = [tensor_hash(image) for image in values[0]]
        called['devices'] = [str(image.device) for image in values[0]]
        return original(*values, **kwargs)
    spans = []
    def gpu_span(name, function):
        def measured(*values, **kwargs):
            start, end = torch.mps.Event(enable_timing=True), torch.mps.Event(enable_timing=True)
            start.record()
            result = function(*values, **kwargs)
            end.record()
            spans.append((name, start, end))
            return result
        return measured
    with torch.inference_mode(), ExitStack() as stack:
        stack.enter_context(patch.object(policy.model, 'sample_actions_entity', observed))
        for name in ('_prefix_with_entities', '_denoise_step_entity'):
            stack.enter_context(patch.object(policy.model, name, gpu_span(name, getattr(policy.model, name))))
        with recorder.stage('actual_actor_B2_sampling_and_sync'):
            prediction = policy.model.sample_actions_entity(*inputs, noise=noise, return_tracking=False)[0]
            torch.mps.synchronize()
        if first:
            with recorder.stage('startup_actual_B2_actions_only_parity_proof'):
                reference = policy.model.sample_actions_entity(*inputs, noise=noise, return_tracking=True)[0]
                torch.mps.synchronize()
                torch.testing.assert_close(reference, prediction, rtol=0, atol=0)
        assert called['images'] == prepared and all(d == 'mps:0' for d in called['devices'])
        normalized = prediction[:, 0, :6].float().cpu().numpy()
    for name, start, end in spans:
        recorder.gpu.append(dict(barrier=recorder.barrier, stage=name, elapsed_s=start.elapsed_time(end)/1000.,
            scope='same-stream MPS durations, nested in host actor call; first barrier includes separate parity proof'))
    actions = [normalized[i]*c.action_std+c.action_mean for i, c in enumerate(controllers)]
    return actions, dict(per_env=evidence, sampler_prepared_image_sha256=prepared,
        noise_sha256=tensor_hash(noise), actual_actions_sha256=tensor_hash(prediction),
        normalized_first_actions=normalized.tolist(), action_shape=list(prediction.shape),
        actions_only_exact_parity=bool(first))


def optimize(policy, config, optimizer, rows, loops, normalization, initial, parameters, indices, recorder, output, preview):
    arguments = (policy, config, optimizer, rows, loops, normalization, initial, parameters, indices, recorder, output, preview)
    if not getattr(recorder, 'sft_data_detail', False):
        return _optimize_impl(*arguments)
    from so101.control_model.sft_data_probe import SFTDataProbe
    probe = SFTDataProbe(active=lambda: 'SFT_B4_data_fresh_renders_and_collate' in recorder.stack)
    with probe.capture(sys.modules[__name__], loops[0].renderer, [loop.sim for loop in loops]):
        result = _optimize_impl(*arguments)
    result['sft_data_probe'] = probe.snapshot(result['render_records'])
    return result


def _optimize_impl(policy, config, optimizer, rows, loops, normalization, initial, parameters, indices, recorder, output, preview):
    with recorder.stage('SFT_B4_data_fresh_renders_and_collate'):
        datasets = [OnlineTeacherDataset(rows[i], loops[i].renderer, loops[i].sim.model,
                    mj.MjData(loops[i].sim.model), policy.config.chunk_size, normalization, initial[i]) for i in range(2)]
        for dataset in datasets: dataset.begin_batch(reuse_history=True)
        samples, records, order = [], [], []
        for index in indices:
            for env_id, dataset in enumerate(datasets):
                before = len(dataset.render_records)
                sample = dataset[index]
                samples.append(sample)
                records.extend([dict(r, env_id=env_id) for r in dataset.render_records[before:]])
                order.append([index, env_id])
        batch = default_collate(samples)
        assert batch['images'].shape[:2] == (4, 4)
        hashes = verify_consumed_images(batch, records)
        if not preview:
            from train_rust_hold_imitation import persist_batch_preview
            preview.update(persist_batch_preview(batch, records, output/'actual_two_env_B4_input.png'))
        expected = tensor_hash(batch['images'])
    profile, boundary = {}, {}
    probe = policy.model.action_out_proj.weight
    previous = probe.detach().clone()
    policy.train(); optimizer.zero_grad(set_to_none=True)
    with recorder.stage('actual_SFT_B4_forward_preprocess_and_sync'), observe_entity_forward(policy.model, boundary):
        losses, _, _ = trainer.supervised_batch_losses(policy, batch, config, 'mps', 'known', False,
                1., 1., 0., 0., micro_batch_size=4, benchmark_profile=profile)
        loss = losses['action_loss']
        torch.mps.synchronize()
    assert profile['device_input_sha256'] == expected
    assert boundary['forward_image_sha256'] == profile['prepared_image_sha256']
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite B4 loss')
    with recorder.stage('actual_SFT_B4_backward_and_sync'):
        loss.backward(); torch.mps.synchronize()
    with recorder.stage('actual_SFT_B4_AdamW_and_sync'):
        gradient = float(torch.nn.utils.clip_grad_norm_(parameters, 10))
        if not np.isfinite(gradient) or gradient <= 0: raise FloatingPointError('Nonfinite/zero B4 gradient')
        optimizer.step(); torch.mps.synchronize()
    delta = float((probe.detach()-previous).abs().max())
    if not np.isfinite(delta) or delta <= 0: raise AssertionError('No B4 parameter update')
    return dict(loss=float(loss.detach()), gradient_norm=gradient, parameter_max_abs_change=delta,
        input_image_sha256=hashes, input_boundary=boundary, input_profile=profile,
        render_records=records, sample_order=order, optimizer_batch=4, micro_batch=4)


def run(args):
    if not args.benchmark_only_allow_unadmitted or args.decisions != 12 or args.samples != 64:
        raise ValueError('NEW benchmark is fixed 12 barriers, 64spp and explicit nonexpert opt-in')
    if not args.output.resolve().is_relative_to(ROOT/'outputs') or args.output.resolve() == ROOT/'outputs':
        raise ValueError('Use isolated repository outputs subdirectory')
    if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError('Native MPS required without fallback')
    args.output.mkdir(parents=True, exist_ok=False)
    args.output_created_this_process = True
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.mps.manual_seed(args.seed)
    recorder = Record()
    recorder.sft_data_detail = args.sft_data_detail
    log = dict(kind='NEW-two-env-actorB2-SFTB4-performance', status='starting', benchmark_only=True,
        checkpoint=False, task_learning_claim=False, steps=[], episodes=[], barriers=[],
        dispatch=args.dispatch, samples=64, native_stage_names=list(NATIVE_STAGE_NAMES),
        native_stage_scope='Per-action native cumulative WALL counter deltas, cold queries excluded. Nested within child step, not extra critical path or GPU kernels.',
        scope='Actual closed-loop B2 actor/B4 SFT; nonexpert scripted temporal targets. No RL or learning proof.')
    path = args.output/'live_input_training.json'
    workers, sims = None, []
    def save():
        log['host_events'] = recorder.events
        log['sampler_gpu_spans'] = recorder.gpu
        if workers: log['worker_roundtrips'] = workers.roundtrips
        atomic_json(path, log)
    save()
    try:
        if args.sft_data_detail:
            from so101.control_model.sft_data_probe import calibrate_wrapper
            log['sft_probe_wrapper_calibration'] = calibrate_wrapper()
        with recorder.stage('startup_scene_and_parent_FK_compile'):
            trace, temporary_world, sim, names, target, ticks = trainer.load_scene(args.trace, args.data_root)
            del temporary_world
            sims.append(sim)
            _, other_world, other, other_names, other_target, other_ticks = trainer.load_scene(args.trace, args.data_root)
            del other_world
            assert names == other_names and target == other_target and ticks == other_ticks
            np.testing.assert_array_equal(sim.limits, other.limits)
            sims.append(other)
            normalization = trainer.normalization_from_script(trace, sim)
            xml = args.trace.parents[2]/'families'/Path(trace['entry']['root']).name/'model.xml'
            fixtures = [dict(env_id=i, xml=str(xml), xml_sha256=trace['entry']['files_sha256']['model.xml'],
                assets=str(args.data_root/'lego-canonical/piles/assets/robot-model/assets'),
                initial_qpos=trace['rows'][0]['pre_qpos'], target=target) for i in range(2)]
        with recorder.stage('startup_two_independent_native_workers'):
            workers = Workers(fixtures, args.output, recorder)
        log.update(worker_ready=workers.ready, worker_pids=[p.pid for p in workers.processes],
                   parent_pid=os.getpid(), source_trace_sha256=protocol.file_sha(args.trace),
                   worker_fixtures=fixtures, normalization=normalization)
        with recorder.stage('startup_model_load_attach_transfer'):
            policy = trainer.SmolVLAPolicy.from_pretrained(args.pretrained)
            config = trainer.EntityModelConfig(history_steps=4, depth_input=True)
            trainer.attach_entity_modules(policy, config)
            probes = {name: tensor_hash(parameter.detach().float()) for name, parameter in
                [('action_out_proj', policy.model.action_out_proj.weight),
                 ('history_motion_proj', policy.model.history_motion_proj[0].weight),
                 ('entity_numeric_proj', policy.model.entity_numeric_proj[0].weight)]}
            policy.to('mps'); policy.model.vlm_with_expert.lm_expert.float()
            parameters = [p for p in policy.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=1e-10)
        profile = json.loads(DEFAULT_PROFILE.read_text()); profile.update(samples=64, threads=1, width=320, height=240)
        with recorder.stage('startup_one_main_thread_Metal_renderer'):
            renderer = trainer.instrumented_renderer(sim.model, profile)
        renderer.render = recorder.wrap('actual_main_thread_Metal_scene_trace_readback', renderer.render)
        fields = ('geom_type','geom_group','geom_size','geom_pos','geom_quat','geom_rgba','geom_matid',
                  'mat_rgba','mesh_vert','mesh_normal','mesh_face','cam_fovy','cam_pos','cam_quat')
        for field in fields:
            np.testing.assert_array_equal(getattr(sim.model, field), getattr(other.model, field))
        pipeline = [str(Path(__file__).relative_to(ROOT)), 'scripts/native_training_worker.py',
            'scripts/assess_rust_worker_overlap.py','scripts/train_rust_online.py',
            'src/so101/control_model/rust_online.py','src/so101/control_model/live_rust_input.py',
            'src/so101/control_model/simulation_dataset.py','src/so101/control_model/modeling_entity_smolvla.py',
            'src/so101/evaluate_entity_sim.py','src/so101/train_entity_sim.py','src/so101/pathtrace_recordings.py',
            'src/so101/robot_sim.py', 'src/so101/control_model/sft_data_probe.py']
        identity = dict(initial_parameter_sha256=probes, normalization=normalization,
            source_trace_sha256=protocol.file_sha(args.trace),
            source_sha256={p: protocol.file_sha(ROOT/p) for p in pipeline},
            parameters=dict(trainable=sum(p.numel() for p in parameters),
                            frozen=sum(p.numel() for p in policy.parameters() if not p.requires_grad)),
            model_config={key: getattr(policy.config,key) for key in ('num_steps','chunk_size','max_action_dim','max_state_dim','use_cache')},
            renderer_profile=dict(renderer.profile), renderer_variant=renderer.variant,
            geometry_sha256={f: hashlib.sha256(getattr(sim.model,f).tobytes()).hexdigest() for f in fields},
            native_sha256=protocol.PINNED_NATIVE, seed=args.seed,
            actor_batch=2, optimizer_batch=4, micro_batch=4, history=4, decisions=12,
            update_order='barrier-major then env0,env1; one update after each two barriers',
            actions_only=True, actor_noise='fresh per-call B2 seeded generator; first parity shares only same-call noise',
            vision_batching=False, sft_data_detail=args.sft_data_detail,
            shared_main_thread_model_renderer=True)
        assert len(probes)==3 and identity['model_config']['num_steps']==10
        if args.reference_run:
            reference = json.loads(args.reference_run.read_text())
            assert reference['status']=='completed' and len(reference['steps'])==6
            if reference['controlled_identity'] != identity:
                raise RuntimeError('Controlled source/model/normalization/renderer/seed identity mismatch')
        log['controlled_identity'] = identity
        loops = [WorkerLoop(workers.ready[i]['value'], sims[i], names, renderer, ticks, target, trace['fps']) for i in range(2)]
        # Every segmentation call restores ownership AND offscreen FBO after Metal.
        for item in sims:
            original = item._segmentation_image
            def owned_segmentation(original=original, item=item):
                with recorder.stage('GL_context_and_offscreen_FBO_restore_and_labels'):
                    item.renderer._gl_context.make_current()
                    mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, item.renderer._mjr_context)
                    return original()
            item._segmentation_image = owned_segmentation
        with recorder.stage('startup_two_fresh_observations_and_noise'):
            for i, loop in enumerate(loops):
                loop.observe()
                import cv2
                assert cv2.imwrite(str(args.output/f'initial_env{i}.png'), loop.pixels[:,:,::-1])
            controllers = [trainer.controller_for(policy, config, normalization, loops[i], args.seed+i) for i in range(2)]
        initial = [loop.state().tolist() for loop in loops]
        rows = [[], []]
        preview = {}
        log.update(status='training', startup_seconds=time.perf_counter()-ENTRY,
                   cpu_rss_after_startup_bytes=protocol.process_rss(workers.processes))
        save()
        for index in range(12):
            recorder.barrier = index+1
            barrier_start = time.perf_counter()
            policy.eval()
            with recorder.stage('control_barrier_total'):
                with recorder.stage('actual_actor_B2_total'):
                    actions, inference = actor(policy, controllers, loops, recorder, args.output, index==0)
                with recorder.stage('action_boundary_and_commands'):
                    prepared = [loop.prepare(action) for loop,action in zip(loops,actions,strict=True)]
                with recorder.stage('native_worker_dispatch_barrier_total'):
                    responses = workers.step([p[0] for p in prepared], index, args.dispatch)
                with recorder.stage('post_state_grade_FK_fresh_RGB_history'):
                    for env_id, loop in enumerate(loops):
                        transition = loop.finish(prepared[env_id][1], responses[env_id])
                        teacher = loop.sim.encode(np.asarray(trace['rows'][index]['goal_radians']))
                        rows[env_id].append({**loop.observations[-1], 'action': teacher.tolist(),
                                             'executed_action': transition['executed_action']})
                        loop.observe()
                        controllers[env_id].observe(loop, np.asarray(transition['executed_action']))
            barrier_s = time.perf_counter()-barrier_start
            log['barriers'].append(dict(index=index+1, control_seconds=barrier_s, inference=inference))
            if index%2==1:
                update_start = time.perf_counter()
                with recorder.stage('real_SFT_B4_update_total'):
                    result = optimize(policy,config,optimizer,rows,loops,normalization,initial,parameters,
                                      [index-1,index],recorder,args.output,preview)
                result.update(step=len(log['steps'])+1, online_decisions=2*(index+1),
                              step_seconds=time.perf_counter()-update_start)
                log['steps'].append(result)
                print(json.dumps({k:result[k] for k in ('step','loss','gradient_norm','parameter_max_abs_change')}),flush=True)
            log['episodes'] = [dict(env_id=i, split='benchmark-training-source', transitions=loop.transitions,
                 observations=loop.observations, snapshot_sha256=loop.snapshot_sha256) for i,loop in enumerate(loops)]
            log['memory'] = dict(parent_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                mps_current_allocated_bytes=torch.mps.current_allocated_memory(),
                mps_driver_allocated_bytes=torch.mps.driver_allocated_memory())
            save()
        with recorder.stage('separate_same_build_native_reset_and_full_tape_replay_proof'):
            proofs = workers.proof()
        for episode,proof in zip(log['episodes'],proofs,strict=True): episode['reset_parity']=proof
        log.update(status='completed', total_seconds=time.perf_counter()-ENTRY,
            actual_input_preview=preview, cpu_rss_after_training_bytes=protocol.process_rss(workers.processes),
            input_history_scope='independent per-env history; no teacher actions in actor history; current target only SFT')
        save()
    finally:
        if workers: workers.close()
        for sim in sims: sim.close()
        if path.exists():
            log['cleanup_finished_seconds_since_entry']=time.perf_counter()-ENTRY
            save()
    atomic_json(args.output/'summary.json',{k:v for k,v in log.items() if k not in ('episodes','steps','host_events','worker_roundtrips','barriers')})
    atomic_json(args.output/'combined_host_trace.json',dict(scope='Host inclusive wall only; do not sum nested durations or concurrent child times.',
        traceEvents=[dict(name=e['stage'],ph='X',pid=os.getpid(),tid=1,ts=e['start_s']*1e6,dur=e['wall_s']*1e6,
                          args=dict(barrier=e['barrier'],parent=e['parent'])) for e in recorder.events]))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--trace',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dispatch',choices=['serial','parallel'],required=True)
    parser.add_argument('--decisions',type=int,default=12)
    parser.add_argument('--samples',type=int,default=64)
    parser.add_argument('--seed',type=int,default=64000)
    parser.add_argument('--pretrained',default='lerobot/smolvla_base')
    parser.add_argument('--reference-run',type=Path)
    parser.add_argument('--sft-data-detail',action='store_true',help='Additive bounded host attribution; no render/model/operator changes')
    parser.add_argument('--benchmark-only-allow-unadmitted',action='store_true')
    args=parser.parse_args();args.output_created_this_process=False
    try:
        with patch.object(mj,'mj_step',side_effect=AssertionError('MuJoCo dynamics forbidden')):
            run(args)
    except Exception as error:
        path=args.output/'live_input_training.json'
        if args.output_created_this_process and path.exists():
            log=json.loads(path.read_text());log.update(status='error',error=f'{type(error).__name__}: {error}')
            atomic_json(path,log)
        raise
