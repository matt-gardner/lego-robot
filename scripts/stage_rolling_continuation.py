"""Prepare a NEW managed output that continues a stopped run on the current SFT view. Launches nothing."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from so101.control_model.files import read, sha, write
from so101.sft_view import SftView, current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--store', type=Path, required=True, help='data/sft')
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
    os.link(blob, out / 'training_state.pt')
    write(dst / 'parent-receipt.json', receipt)
    history = src / 'training/validation_history.json'
    if history.is_file():
        write(out / 'validation_history.json', [h for h in read(history) if h['step'] <= receipt['step']])
    if (src / 'training/validation_set.json').is_file():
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
    repo = Path(__file__).resolve().parents[1]
    prepared.update(argv=argv, cwd=str(repo), log_root=str(out))
    prepared['env']['PYTHONPATH'] = str(repo / 'src')
    prepared['env']['SO101_LDRAW_SOURCE'] = str(args.store.resolve().parent / 'catalog/source')
    write(dst / 'prepared.json', prepared)
    print(dst, receipt['step'], receipt['training_state_sha256'])


if __name__ == '__main__':
    main()
