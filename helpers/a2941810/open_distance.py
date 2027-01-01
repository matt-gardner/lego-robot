"""The told distance on a model that has none yet: the constants for our arm, camera, tokenizer and the checkpoint's normalization."""
import os
from pathlib import Path


def open_distance(policy, config, normalization):
    """Adds the input, starting without effect. Returns the new settings; does nothing for a model that has it."""
    if config.told_distance is not None:
        return config
    from so101.control_model.command import ROLE_PROMPTS
    from so101.control_model.seen_scene import wrist_rig
    from so101.control_model.told_distance import settings
    from so101.off_path import robot_geometry
    from so101.train_entity_sim import tokenize

    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    words, mask = tokenize(tokenizer, [ROLE_PROMPTS['destination'], ROLE_PROMPTS['object']], config.role_token_length, 'cpu')
    goal, piece = (words * mask).tolist()
    assert goal != piece
    robot = robot_geometry(str(sorted((Path(os.environ['LEGO_ROOT']) / 'data/robot').glob('robot-*.json'))[0]))
    return policy.model.open_told_distance(settings(robot, wrist_rig(), goal, normalization))
