"""Prepare a new SFT run from the base model on the latest published view. Starts nothing.

usage: prepare_live_run.py DATA OUTPUT [--steps N] [--samples N] [--workers N]

Writes OUTPUT/prepared.json and prints the commands that start, watch and stop
the run. The trainer opens the view that is current when it starts, then adopts
later ones by itself.
"""
import argparse
import json
from pathlib import Path
import shlex
import sys

from so101.cloud_checkpoint import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--learning-rate', default='1e-5')
    parser.add_argument('--schedule', default='constant', choices=('constant', 'triangular', 'warmup-constant'))
    parser.add_argument('--warmup-fraction', type=float, default=.1)
    parser.add_argument('--checkpoint-seconds', type=float, default=300)
    parser.add_argument('--validation-interval', type=int, default=150, help='150 keeps about 240 validation windows under a tenth of the run')
    args = parser.parse_args()
    data, output, repo = args.data.absolute(), args.output.absolute(), Path(__file__).resolve().parents[1]
    models = data.parent / 'hf/hub/models--lerobot--smolvla_base/snapshots'
    base, = models.iterdir()
    training = output / 'training'
    if output.exists():
        raise FileExistsError(output)
    argv = [sys.executable, '-m', 'so101.train_entity_sim', '--collection', data / 'sft', '--output', training,
            '--training-state', training / 'training_state.pt', '--pretrained', base, '--device', 'mps', '--history-steps', 4,
            '--depth-mode', 'blind', '--trainable-scope', 'all', '--batch-size', 32, '--micro-batch-size', 32, '--no-paired-batches',
            '--supervised-validation-probe', '--validation-interval', args.validation_interval, '--steps', args.steps,
            '--learning-rate', args.learning_rate, '--learning-rate-schedule', args.schedule, '--warmup-fraction', args.warmup_fraction, '--seed', 61000, '--checkpoint-seconds', args.checkpoint_seconds,
            '--render-samples', args.samples, '--render-workers', args.workers]
    env = dict(PYTHONPATH=repo / 'src', HF_HOME=data.parent / 'hf', HF_HUB_OFFLINE=1, HF_HUB_DISABLE_TELEMETRY=1, PYTORCH_ENABLE_MPS_FALLBACK=0,
               SO101_LDRAW_SOURCE=(data / 'catalog/source').resolve(), PYTHONDONTWRITEBYTECODE=1, PYTHONUNBUFFERED=1, OMP_NUM_THREADS=1,
               OPENBLAS_NUM_THREADS=1, TOKENIZERS_PARALLELISM='false')
    output.mkdir(parents=True)
    atomic_json(output / 'prepared.json', dict(argv=[str(x) for x in argv], cwd=str(repo), env={k: str(v) for k, v in env.items()},
                                               max_seconds=None, log_root=str(training)))
    q = shlex.quote
    python = f'env PYTHONPATH={q(str(repo / "src"))} {q(sys.executable)} {q(str(repo))}/scripts'
    print(json.dumps(dict(
        start=f'caffeinate -i {python}/sync_gpu_dashboard.py --local --job-id {q(output.name)} --output {q(str(output))} --launch-command {q(str(output / "prepared.json"))}',
        keep_verified_checkpoints=f'{python}/watch_dense_verified_states.py {q(str(output))}',
        stop=f'touch {q(str(output / "STOP"))}'), indent=1))


if __name__ == '__main__':
    main()
