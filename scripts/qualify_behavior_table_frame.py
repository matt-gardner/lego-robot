"""Read-only source-state table-frame correction; never changes original receipts."""
import argparse
import json
from pathlib import Path

from so101.rust_behavior_collection import geometry_measurements, load
from so101.rust_demonstrations import digest, validate_transition, write_new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--command-folder', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    scene = load(args.root/'scene.json')
    command = load(args.command_folder/'command.json')
    original_path = args.command_folder/'qualification.json'
    original = load(original_path)
    rows = []
    previous = None
    for source in original['source_frames']:
        path = args.root/source['path']
        if digest(path) != source['sha256']:
            raise ValueError('original tape changed')
        for line in path.read_text().splitlines():
            row = json.loads(line)
            validate_transition(row, scene['mapping'], previous)
            rows.append(row)
            previous = row['post']
    measurements = geometry_measurements(args.root, rows, scene, command)
    record = dict(schema='rust-behavior-table-frame-correction-v1',
        parent_qualification=dict(path=str(original_path), sha256=digest(original_path)),
        qualifier_source_sha256=digest(Path(__file__)),
        measurement_source_sha256=digest(Path(__file__).parents[1]/'src/so101/rust_behavior_collection.py'),
        original_receipt_unchanged=True, original_mistake='assumed table z0 instead of actual compiled plane',
        corrected_measurements=measurements, state_action_transitions=len(rows),
        useful_command_success=False, training_ready_starts=0,
        reason='Original VIEW had no prospective unmet framing/acquisition goal; retain as image-guided motion smoke only, not useful-success count',
        calibrated_force_grade='unresolved', admitted=False)
    write_new(args.output, record)
    print(json.dumps(dict(output=str(args.output), sha256=digest(args.output),
        table=measurements['table_plane'], final_table_gap_m=measurements['table_gap_m'][-1],
        useful_command_success=False), indent=2))


if __name__ == '__main__':
    main()
