"""Render the scenes of a set of corrections once and keep them, for ``train_entity_sim --panels NAME=FILE``. CPU only.

usage: render_panel.py SET/sft WEIGHTS OUT.pkl [--training] [--most 66] [--draws 2]      WEIGHTS gives the model's settings and scaling
"""
import argparse
import json
from pathlib import Path
import pickle


def main():
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.same_state import SameState

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('set', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--training', action='store_true', help='a set for training, to tell learning from memorising')
    parser.add_argument('--most', type=int, default=66, help='most scenes')
    parser.add_argument('--draws', type=int, default=2)
    parser.add_argument('--errors', default='{}', help='for a model with a seen command: how far what it is told is from the truth, as JSON')
    args = parser.parse_args()
    config = EntityModelConfig(**json.loads((args.weights / 'entity_config.json').read_text()))
    normalization = json.loads((args.weights / 'metadata.json').read_text())['normalization']

    def make(root):
        return EntityTrajectoryDataset(root, 50, config.history_steps, config.max_entities, normalization=normalization, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights,
                                       seen_command=Errors(**json.loads(args.errors)) if config.seen_command else None)

    panel = SameState(args.set, make, seed=961000, most=args.most, renderer={'samples': 256}, draws=args.draws, training=args.training)
    part = args.out.with_suffix('.part')
    part.write_bytes(pickle.dumps(panel))
    part.replace(args.out)
    print(json.dumps(dict(file=str(args.out), scenes=len(set(panel.states)), examples=len(panel.samples), piles=len(set(panel.piles)))))


if __name__ == '__main__':
    main()
