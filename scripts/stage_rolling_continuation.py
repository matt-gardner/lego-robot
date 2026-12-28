"""Prepare a NEW managed output that continues a stopped run on the current SFT view. Launches nothing."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from so101.control_model.files import read, sha, write
from so101.control_model.rolling_native_admission import identity
from so101.control_model.rolling_resident import digest
from so101.control_model.seen_command import Errors
from so101.sft_view import SftView, current, motion_statistics, same_normalization

NEW_WEIGHT = 'model.history_motion_extra.weight'
HISTORY_LENGTH = 1.  # Usual length of a history frame's embedding in the weights this began with; measured.


def add_motion_inputs(state, motion):
    """Give a saved training state the zero-started weights for ``motion``, as if they had been there and never moved."""
    import torch

    if 'motion_inputs' in state['log']:
        raise ValueError('this state already has motion inputs')
    group, = state['optimizer']['param_groups']
    names = list(state['model'])
    if group['params'] != list(range(len(names))) or len(state['optimizer']['state']) != len(names):
        raise ValueError('optimizer entries do not follow the saved weights')
    # The new layer is the model's last module, so its weight comes last here too.
    weight = torch.zeros(state['model']['model.history_motion_proj.0.weight'].shape[0], 12)
    state['model'][NEW_WEIGHT] = weight
    slot = state['optimizer']['state'][0]
    state['optimizer']['state'][len(names)] = {name: value.clone() if name == 'step' else torch.zeros_like(weight) for name, value in slot.items()}
    group['params'].append(len(names))
    state['log']['motion_inputs'] = motion
    state['log']['run_config']['motion_inputs'] = motion['kind']


def use_box_sights(state):
    """Let a saved training state continue with direction and apparent size instead of image-plane boxes.

    AdamW's moments of the two input and two output tensors that change are carried over like their weights, and
    the step count stays, because every tensor of a checkpoint must be at the same step. A number without a
    counterpart starts with no momentum and the usual gradient size of the two position numbers beside it, so
    its first updates are neither blocked nor oversized. Everything else continues untouched.
    """
    from so101.control_model.modeling_entity_smolvla import moments_from_boxes, sights_from_boxes

    if state['log'].get('box_sights'):
        raise ValueError('this state already uses box_sights')
    group, = state['optimizer']['param_groups']
    names = list(state['model'])
    if group['params'] != list(range(len(names))) or len(state['optimizer']['state']) != len(names):
        raise ValueError('optimizer entries do not follow the saved weights')
    slots = {name: state['optimizer']['state'][i] for i, name in enumerate(names)}
    for name, (first, second) in moments_from_boxes(slots).items():
        slots[name].update(exp_avg=first, exp_avg_sq=second)
    state['model'].update(sights_from_boxes(state['model']))
    state['log']['box_sights'] = state['log']['run_config']['box_sights'] = True


def use_seen_command(state, errors):
    """Let a saved training state that uses ``box_sights`` continue with what a real robot can be told, see ``seen_command``.

    Weights and AdamW's moments of the input and output tensors that change are carried over as far as they mean the same;
    the learned "no box" state comes last, as in the model. The average of a finished round no longer fits and is dropped.
    """
    from so101.control_model.modeling_entity_smolvla import seen_from_sights, seen_moments

    if not state['log'].get('box_sights') or state['log'].get('seen_command') is not None:
        raise ValueError('only a state that uses box_sights can change to a seen command')
    group, = state['optimizer']['param_groups']
    names, slots = list(state['model']), state['optimizer']['state']
    if group['params'] != list(range(len(names))) or len(slots) != len(names):
        raise ValueError('optimizer entries do not follow the saved weights')
    weights, moments = seen_from_sights(state['model']), seen_moments({name: slots[i] for i, name in enumerate(names)})
    slots[len(names)] = {name: value.clone() for name, value in slots[0].items()}
    group['params'].append(len(names))
    state['model'].update(weights)
    for i, name in enumerate(state['model']):
        if name in moments:
            slots[i].update(exp_avg=moments[name][0], exp_avg_sq=moments[name][1])
    del state['log']['box_sights'], state['log']['run_config']['box_sights']
    state['log']['seen_command'] = state['log']['run_config']['seen_command'] = asdict(errors)
    state.pop('average', None)


def add_model_parts(state, role_only=False, hideable_past=False, seed=0):
    """Let a saved training state continue with a box predictor that is not told the box, and with a marker for hidden history.

    The predictor keeps its weights; it has to learn again what it read from the box. The marker starts as a random
    direction as long as what it stands for: zeros would be a real position, the mean. It gets no momentum.
    """
    import torch

    group, = state['optimizer']['param_groups']
    names, parts = list(state['model']), state['log'].setdefault('model_parts', {})
    if group['params'] != list(range(len(names))) or len(state['optimizer']['state']) != len(names):
        raise ValueError('optimizer entries do not follow the saved weights')
    if role_only:
        parts['role_only_tracking'] = True
    if hideable_past and not parts.get('hideable_past'):
        weights = state['model']
        bias = weights['model.history_motion_proj.2.bias'].float()
        direction = torch.randn(1, len(bias), generator=torch.Generator().manual_seed(seed))
        marker = direction / direction.norm() * HISTORY_LENGTH
        weights['model.hidden_past.weight'] = marker
        slot = state['optimizer']['state'][0]
        state['optimizer']['state'][len(names)] = {name: value.clone() if name == 'step' else torch.zeros_like(marker) for name, value in slot.items()}
        group['params'].append(len(names))
        parts['hideable_past'] = True


def change_evaluation(state, view):
    """Let a saved training state continue on a view whose validation set or training recordings changed.

    Weights, optimizer, step count and schedule stay. The sampler starts a new pass, because
    windows its plan reserved may be gone. Input and output scaling must be the same.
    """
    log = state['log']
    config, plan = log['run_config'], dict(log['ready_checkpoint_plan'])
    if plan.pop('sha256') != digest(plan):
        raise ValueError('corrupt sampler checkpoint')
    if not same_normalization(log['dataset']['normalization'], view.report['normalization']):
        raise ValueError('the view has another normalization')
    before = plan['pin']['revision']
    plan.update(pin={'revision': view.revision}, epoch=plan['epoch'] + 1, expected=[], committed=[], historical_debt=[], repaid=[], carried=[], previous_round=None)
    log['ready_checkpoint_plan'] = dict(plan, sha256=digest(plan))
    config.update(dense_data_identity=identity(view), validation_sources=list(view.report['validation_segments']))
    log.setdefault('evaluation_changes', []).append(dict(step=state['step'], before=before, after=view.revision))


def change_recordings(state, view):
    """Let a saved training state continue on a view that differs only in its training recordings: the sampler starts a new pass, and the scores go on as one series.

    The held-out recordings and the scaling must be the very same ones, so old and new scores measure the same thing.
    """
    if state['log']['run_config']['dense_data_identity'] != identity(view):
        raise ValueError('the held-out recordings or the scaling differ too: that is a new evaluation')
    change_evaluation(state, view)
    state['log']['evaluation_changes'].pop()
    state['log'].setdefault('recording_changes', []).append(dict(step=state['step'], after=view.revision))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--store', type=Path, required=True, help='data/sft')
    parser.add_argument('--add-motion-inputs', choices=('off', 'changes', 'both'), default='off',
                        help='give the model scaled motion inputs from here on; they start at zero, so its first predictions are unchanged')
    parser.add_argument('--box-sights', action='store_true',
                        help='describe piece and goal by direction and apparent size from here on, instead of image-plane boxes')
    parser.add_argument('--seen-command', type=lambda text: Errors(**json.loads(text)), metavar='ERRORS',
                        help='from here on tell the policy piece and goal as a real robot could know them, with these errors as JSON, {} for none; the first time this converts the weights')
    parser.add_argument('--goal-mask-weight', type=float, help="also predict the goal's marked spot from here on, with this weight in the loss")
    parser.add_argument('--seen-frames', type=Path, metavar='FILE', help='when the piece comes into view in every held-out grasp, for the split score')
    parser.add_argument('--blind-grasps', type=Path, nargs='*', default=[], metavar='FILE', help='lists of grasps that turn before the piece is in view; needs a seen command')
    parser.add_argument('--off-path', type=float, metavar='CHANCE',
                        help='chance from here on that a free-space window is shown with the arm beside its path; without it the run keeps what it had')
    parser.add_argument('--depth-beta', type=float, help='error in log depth beyond which the depth loss is linear, from here on')
    parser.add_argument('--depth-weight', type=float, help='its weight')
    parser.add_argument('--box-to-base', type=float, metavar='SHARE', help="train the base model with this share of the box loss's gradient from here on")
    parser.add_argument('--open-prefix', action='store_true', help='from here on all inputs see each other both ways: the picture also looks at the boxes and the arm')
    parser.add_argument('--hide-past', type=float, metavar='CHANCE', help='chance from here on that a window hides the older frames of the arm history')
    parser.add_argument('--corrections', nargs=5, metavar=('VIEW', 'PER_STEP', 'WEIGHT', 'GROUPS', 'WORKERS'), help='planner corrections beside the main batch from here on')
    parser.add_argument('--corrections-closing', type=float, help="share of 'close and lift' among the single correction windows from here on; 0.15 without it")
    parser.add_argument('--corrections-at-decision', type=float, metavar='CHANCE', help='chance from here on that a single correction window begins where the planner took over; 0.5 without it')
    parser.add_argument('--corrections-turned', type=int, metavar='SCENES', help='scenes per step from here on that come with several turns of their target; none without it')
    parser.add_argument('--corrections-newest', type=float, metavar='SHARE', help='share of the corrections drawn from the newest recordings from here on')
    parser.add_argument('--corrections-reserved', metavar='NAME', help='a named newest set of which every step gets one state with all its targets from here on')
    parser.add_argument('--corrections-instead', type=json.loads, metavar='JSON', help='newest sets that take the place of older single grasps from here on, see the trainer')
    parser.add_argument('--learning-rate-fall', type=float, nargs=2, metavar=('HIGH', 'LOW'), help='learning rate that falls within the steps from here, needs --score-every and --steps-from-here')
    parser.add_argument('--average-last', type=int, metavar='N', help='also save the average weights of about the last N steps')
    parser.add_argument('--micro-batch-size', type=int, choices=(8, 16, 32), help='windows per backward pass; the same gradient with less memory')
    parser.add_argument('--render-workers', type=int, help='render processes of the main batch')
    parser.add_argument('--mps-limit-gb', type=float, help='most memory of the GPU part')
    parser.add_argument('--renderer-restart-gb', type=float, help='replace a render process that has grown above this')
    parser.add_argument('--panels', nargs='*', default=[], metavar='NAME=FILE', help='scenes rendered beforehand, scored at every validation')
    parser.add_argument('--image-layers', type=int, metavar='N', help='from here on also train the image connector (0) and the last N encoder layers')
    parser.add_argument('--image-rate', type=float, help='their learning rate')
    parser.add_argument('--rate-hold', type=float, metavar='SHARE', help='share of the round before the learning rate begins to fall')
    parser.add_argument('--picture-path', type=float, metavar='TIMES', help="how many times the main rate the action part's questions, keys and values for the other inputs learn at from here on; 1 without it")
    parser.add_argument('--image-warmup', type=int, metavar='N', help='steps over which it rises')
    parser.add_argument('--mask-weight', type=float, help="also predict the told piece's pixels from here on, with this weight in the loss")
    parser.add_argument('--mask-to-base', type=float, metavar='SHARE', help='share of its gradient that trains the action part and the open image parts')
    parser.add_argument('--mask-to-images', type=float, metavar='SHARE', help='the same for the open image parts alone')
    parser.add_argument('--mask-rate', type=float, help='learning rate of the part that predicts it')
    parser.add_argument('--mask-far', type=float, metavar='TIMES', help='how many times a picture counts for it if the piece is in view but far from the fingers')
    parser.add_argument('--stop-if-worse', type=float, metavar='DEGREES', help="end once the arm's error on ordinary windows is this much above the first")
    parser.add_argument('--stop-if-grasps-worse', type=float, metavar='DEGREES', help='the same for ordinary grasps alone')
    parser.add_argument('--stop-if-unsteady', type=float, metavar='TIMES', help='the same for the spread of the turn on a panel of steady turns, as a multiple of the first')
    parser.add_argument('--stop-on-average', action='store_true', help='the stop lines judge the average of --average-last from here on')
    parser.add_argument('--same-state', type=Path, help='evaluation set of one state with several targets')
    parser.add_argument('--steps-from-here', type=int, metavar='N', help='stop after this many steps')
    parser.add_argument('--score-every', type=int, metavar='N', help='score at the start and then every N steps, counted from here')
    parser.add_argument('--keep-every', type=int, metavar='N', help='keep weights and optimizer every N steps from here, needs --steps-from-here')
    parser.add_argument('--home', type=Path, help='root of the data now, in place of the one the parent ran with')
    parser.add_argument('--new-evaluation', action='store_true',
                        help='the view was corrected: continue the weights and optimizer with a new sampling plan and a fresh validation history')
    parser.add_argument('--new-recordings', action='store_true', help='only training recordings changed: a new sampling plan, everything else goes on, the scores too')
    args = parser.parse_args()
    src, dst = args.parent, args.dest
    assert read(src / 'sync_status.json')['state'] != 'running'
    processes = subprocess.check_output(['ps', '-axo', 'command='], text=True).splitlines()
    assert not any(' -m so101.train_entity_sim ' in line for line in processes), 'live optimizer'
    root = args.store / 'revisions' / current(args.store)
    SftView(root)
    receipt = read(src / 'checkpoint_receipt.json')
    blob = src / 'verified_dense_states' / (receipt['training_state_sha256'] + '.pt')
    assert receipt['retained']['current'] == dict(sha256=sha(blob), step=receipt['step'])
    prepared = json.loads((src / 'prepared.json').read_text())
    out = dst / 'training'
    out.mkdir(parents=True)
    if args.add_motion_inputs == 'off' and not args.new_evaluation and not args.new_recordings and not args.box_sights and args.seen_command is None and not args.box_to_base and not args.hide_past and not args.open_prefix:
        os.link(blob, out / 'training_state.pt')
    else:
        import torch

        state = torch.load(blob, map_location='cpu', weights_only=False)
        receipt = dict(receipt, changed_from=receipt['training_state_sha256'])
        if args.new_recordings:
            change_recordings(state, SftView(root))
        if args.new_evaluation:
            change_evaluation(state, SftView(root))
            receipt['dense_data_identity'] = state['log']['run_config']['dense_data_identity']
        if args.add_motion_inputs != 'off':
            add_motion_inputs(state, dict(motion_statistics(SftView(root).report, args.store.resolve().parent / 'trajectories'), kind=args.add_motion_inputs))
            receipt['motion_inputs_added_to'] = receipt['changed_from']
        if args.box_sights:
            use_box_sights(state)
            receipt['box_sights_from'] = receipt['changed_from']
        if args.seen_command is not None:
            if state['log'].get('seen_command') is None:
                use_seen_command(state, args.seen_command)
                receipt['seen_command_from'] = receipt['changed_from']
        if args.open_prefix:
            state['log'].setdefault('model_parts', {})['open_prefix'] = True  # Another mask, no new weights; optimizer and weights stay.
        if args.box_to_base or args.hide_past:
            add_model_parts(state, bool(args.box_to_base), bool(args.hide_past))
            receipt['model_parts'] = state['log']['model_parts']
        torch.save(state, out / 'training_state.pt')
        receipt.update(training_state_sha256=sha(out / 'training_state.pt'), training_state_bytes=(out / 'training_state.pt').stat().st_size,
                       saved_model_tensor_count=len(state['model']), adam_state_count=len(state['optimizer']['state']))
    write(dst / 'parent-receipt.json', receipt)
    history = src / 'training/validation_history.json'
    if history.is_file():
        # Scores on another validation set are kept for reference, not continued.
        write(out / ('validation_history_before.json' if args.new_evaluation else 'validation_history.json'),
              [h for h in read(history) if h['step'] <= receipt['step']])
    if (src / 'training/validation_set.json').is_file() and not args.new_evaluation:
        shutil.copyfile(src / 'training/validation_set.json', out / 'validation_set.json')
    argv = []
    values = iter(prepared['argv'])
    for value in values:
        if value in ('--dense-current-rgb-only', '--dense-first-hit-labels', '--dense-wrist-graph-reuse', '--dense-resident-piles'):
            continue  # Implied by an SFT view.
        if value in ('--validation-split', '--dense-live-qualification', '--dense-pile-mode', '--dense-pile-parent', '--dense-ready-lanes'):
            next(values)
            continue
        argv.append(value)
    for flag, value in {'--output': out, '--training-state': out / 'training_state.pt', '--collection': root}.items():
        argv[argv.index(flag) + 1] = str(value)
    if args.add_motion_inputs != 'off':
        argv += ['--motion-inputs', args.add_motion_inputs]
    if args.seen_command is not None and '--box-sights' in argv:
        argv.remove('--box-sights')
    if args.box_sights:
        argv.append('--box-sights')
    if args.off_path is not None:
        if '--off-path' in argv:
            del argv[argv.index('--off-path'):argv.index('--off-path') + 2]
        argv += ['--off-path', str(args.off_path)]
    settings = {'--box-to-base': args.box_to_base, '--depth-beta': args.depth_beta, '--depth-weight': args.depth_weight, '--hide-past': args.hide_past, '--same-state': args.same_state}
    if args.corrections:
        settings.update(zip(('--corrections', '--corrections-batch', '--corrections-weight', '--corrections-groups', '--corrections-workers'), args.corrections))
    if args.corrections_closing is not None:
        settings['--corrections-closing'] = str(args.corrections_closing)
    if args.corrections_at_decision is not None:
        settings['--corrections-at-decision'] = str(args.corrections_at_decision)
    if args.corrections_turned is not None:
        settings['--corrections-turned'] = str(args.corrections_turned)
    settings.update({'--rate-hold': args.rate_hold, '--image-layers': args.image_layers, '--image-rate': args.image_rate, '--image-warmup': args.image_warmup, '--picture-path': args.picture_path, '--mask-weight': args.mask_weight, '--mask-to-base': args.mask_to_base, '--mask-rate': args.mask_rate, '--mask-far': args.mask_far, '--mask-to-images': args.mask_to_images, '--seen-command': None if args.seen_command is None else json.dumps(asdict(args.seen_command)), '--goal-mask-weight': args.goal_mask_weight, '--stop-if-worse': args.stop_if_worse, '--stop-if-grasps-worse': args.stop_if_grasps_worse, '--stop-if-unsteady': args.stop_if_unsteady, '--micro-batch-size': args.micro_batch_size, '--render-workers': args.render_workers, '--corrections-newest': args.corrections_newest, '--corrections-reserved': args.corrections_reserved, '--corrections-instead': args.corrections_instead and json.dumps(args.corrections_instead), '--average-last': args.average_last,
                     '--mps-limit-gb': args.mps_limit_gb, '--renderer-restart-gb': args.renderer_restart_gb})
    if args.panels:
        argv += ['--panels', *args.panels]
    if args.seen_frames:
        argv += ['--seen-frames', str(args.seen_frames.absolute())]
    if args.blind_grasps:
        argv += ['--blind-grasps', *(str(file.absolute()) for file in args.blind_grasps)]
    if args.learning_rate_fall:
        if '--learning-rate-fall' in argv:
            del argv[argv.index('--learning-rate-fall'):argv.index('--learning-rate-fall') + 3]
        argv += ['--learning-rate-fall', *map(str, args.learning_rate_fall)]
    for flag, value in settings.items():
        if value is not None:
            if flag in argv:
                del argv[argv.index(flag):argv.index(flag) + 2]
            argv += [flag, str(value)]
    if args.stop_on_average and '--stop-on-average' not in argv:
        argv.append('--stop-on-average')
    here = receipt['step']
    if args.score_every:
        argv[argv.index('--validation-interval') + 1] = str(args.score_every)
        argv += ['--validation-from', str(here)]
    if args.steps_from_here:
        argv += ['--stop-at', str(here + args.steps_from_here)]
        if args.keep_every:
            argv += ['--keep-states', *(str(here + n) for n in range(args.keep_every, args.steps_from_here + 1, args.keep_every))]
    if args.home:  # The base model's files moved with the data.
        old = prepared['env']['HF_HOME'].removesuffix('/hf')
        argv = [sys.executable, *(value.replace(old, str(args.home)) for value in argv[1:])]  # The parent's Python may have moved too.
        prepared['env'] = {key: value.replace(old, str(args.home)) for key, value in prepared['env'].items()}
    repo = Path(__file__).resolve().parents[1]
    prepared.update(argv=argv, cwd=str(repo), log_root=str(out))
    prepared['env']['PYTHONPATH'] = str(repo / 'src')
    prepared['env']['SO101_LDRAW_SOURCE'] = str(args.store.resolve().parent / 'catalog/source')
    write(dst / 'prepared.json', prepared)
    print(dst, receipt['step'], receipt['training_state_sha256'])


if __name__ == '__main__':
    main()
