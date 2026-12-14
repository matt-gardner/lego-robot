"""Pin first/middle/final actual portable states for held-out live-render audits.

No new collection, image generation, FK canonicalization, grading, split or
admission changes. Consumers construct COMPLETE local float64 qpos by names and
mapping, then independently qualify their own real FK and live renderer.
"""
import argparse
import hashlib
import json
from pathlib import Path

from so101.rust_demonstrations import canonical, digest, validate_transition, write_new


def load(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--command-folder', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root, folder = args.root, args.command_folder
    scene, command = load(root/'scene.json'), load(folder/'command.json')
    qualification = load(folder/'qualification.json')
    if digest(root/'scene.json') != command['source_scene_sha256']:
        raise ValueError('frozen scene changed')
    references = [dict(path=str(root/'scene.json'), sha256=digest(root/'scene.json')),
        dict(path=str(folder/'command.json'), sha256=digest(folder/'command.json')),
        dict(path=str(folder/'qualification.json'), sha256=digest(folder/'qualification.json')),
        dict(path=scene['scene_xml_path'], sha256=scene['scene_xml_sha256']),
        dict(path=scene['source_part_manifest'], sha256=scene['source_part_manifest_sha256']),
        *scene['scene_assets']]
    rows, identities, previous = [], [], None
    for source in qualification['source_frames']:
        path = root/source['path']
        if digest(path) != source['sha256']:
            raise ValueError('qualified source tape changed')
        references.append(dict(path=str(path), sha256=source['sha256']))
        for local_index, line in enumerate(path.read_text().splitlines()):
            row = json.loads(line)
            validate_transition(row, scene['mapping'], previous)
            previous = row['post']
            rows.append(row)
            identities.append(dict(source_path=str(path), source_sha256=source['sha256'],
                local_row=local_index, decision_id=row['decision_id']))
    for reference in references:
        if digest(Path(reference['path'])) != reference['sha256']:
            raise ValueError(f"immutable source changed: {reference['path']}")
    selections = [('first', 0, 'pre'), ('middle', len(rows)//2, 'pre'), ('final', len(rows)-1, 'post')]
    states = []
    for name, ordinal, endpoint in selections:
        state = rows[ordinal][endpoint]
        # Hash exact portable source values, not foreign-platform derived FK.
        states.append(dict(state_id=f"{command['command']['command_id']}:{name}:{state['tick']}",
            selection=name, trajectory_row=ordinal, endpoint=endpoint,
            frame_index=ordinal if endpoint == 'pre' else ordinal+1,
            source=identities[ordinal], state=state,
            portable_state_sha256=hashlib.sha256(canonical(state).encode()).hexdigest()))
    args.output.mkdir(parents=True, exist_ok=False, mode=0o755)
    record = dict(schema='actual-lm-portable-render-audit-inputs-v1',
        scope='held out from OLD rendering benchmark only; original family TRAIN/VAL assignment unchanged',
        family_id=command['family_id'], split=command['split'], physics_source=scene['physics'],
        source_geometry_xml=dict(path=scene['scene_xml_path'], sha256=scene['scene_xml_sha256']),
        mapping=scene['mapping'], immutable_source_references=references, states=states,
        actual_trajectory_rows=len(rows), source_camera=scene['camera_contract'],
        qpos_reconstruction='six named joints + EVERY mapped free body xyz/wxyz at declared qpos_offsets; float64; real LOCAL FK required',
        foreign_native_snapshots_forbidden=True, source_fk_not_canonicalized=True,
        review_pngs_are_inputs=False, live_render_required=True,
        requested_renderer=dict(width=320, height=240, samples=64, max_depth=12,
            seed_rule='1108 + declared frame index', camera='wrist_cam', stock_perspective_default=True),
        grade_or_admission_changed=False, input_population_frozen=True,
        source_sha256=digest(Path(__file__)))
    write_new(args.output/'inputs.json', record)
    print(json.dumps(dict(path=str(args.output/'inputs.json'), sha256=digest(args.output/'inputs.json'),
        selections=[dict(state_id=s['state_id'], row=s['trajectory_row'], endpoint=s['endpoint']) for s in states]), indent=2))


if __name__ == '__main__':
    main()
