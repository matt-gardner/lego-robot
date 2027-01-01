"""One plan made of several draws while the hand is near the piece and its jaws are open; everywhere else one draw, as before. Used by validate.py with PLANS_NEAR=8 and PLANS_AS=mean or medoid.

The first draw has the noise that the attempt always had, so attempts pair with those of one draw. ``mean``: the five arm joints are the mean of the draws, the jaws those of the draw
nearest to that mean, because jaws half shut are nobody's plan. ``medoid``: the whole draw that is nearest to all the others. Near: a point of the piece within 40 mm of the
grasp point; open: the last order to the jaws is not shut. The box input is made from the same pose of the piece, so a real arm that can make the one knows the other."""
import time

import numpy as np

NEAR, STEP = .040, 1000003


def combine(draws, scale, rows, way):
    """``draws`` [n, 50, 6] of normalized actions, ``scale`` of each joint: the plan to send. Only the ``rows`` carried out decide what is near."""
    arm = (draws * scale)[:, :rows, :5].reshape(len(draws), -1)
    if way == 'medoid':
        return draws[np.linalg.norm(arm[:, None] - arm[None], axis=-1).sum(1).argmin()]
    plan = draws.mean(0)
    plan[:, 5] = draws[np.linalg.norm(arm - arm.mean(0), axis=1).argmin(), :, 5]
    return plan


def several(policy, renders, count, way, shut, say):
    """Changes ``policy`` and ``renders`` so that decisions near the piece are made of ``count`` draws."""
    from so101.off_path import robot_of
    from so101.rollout_policy import ROWS
    from so101.trajectory_data import load_trajectory

    near, pieces, ask, one, most = {}, {}, renders.ask, policy.decide, max(policy.sizes)
    scale = np.asarray(policy.normalization['action_std'], float)[:6]
    counts = dict(near=0, other=0, seconds=0.)

    def asking(key, folder, look):
        if str(folder) not in pieces:
            from so101.arm_planner import surface_points
            t = load_trajectory(folder)
            pieces[str(folder)] = robot_of(t), t.command['target_index'], np.asarray(surface_points(t.pile.part_bytes[t.command['target_index']]), float)
        from so101.arm_planner import rotation
        robot, target, cloud = pieces[str(folder)]
        hand, now = robot.hand(np.asarray(look['joints'], float)[-1]), np.asarray(look['body_poses'], float)[-1][target]
        there = (hand - now[:3]) @ rotation(now[3:])  # The hand, seen from the piece.
        near[look['seed']] = bool(np.linalg.norm(cloud - there, axis=1).min() <= NEAR and np.asarray(look['previous_applied'], float)[-1][5] >= shut)
        ask(key, folder, look)

    def decide(samples, seeds, noise_scale=0.):
        chunks, path = one(samples, seeds, noise_scale)
        own = [i for i, seed in enumerate(seeds) if near.pop(seed)]
        counts['near'] += len(own)
        counts['other'] += len(seeds) - len(own)
        jobs, more, began = [(i, d) for i in own for d in range(1, count)], {i: [chunks[i]] for i in own}, time.perf_counter()
        for low in range(0, len(jobs), most):
            some = jobs[low:low + most]
            for (i, _), chunk in zip(some, one([samples[i] for i, _ in some], [(seeds[i] + STEP * d) & 0x7fffffff for i, d in some], 0.)[0], strict=True):
                more[i].append(chunk)
        counts['seconds'] += time.perf_counter() - began
        if own:
            chunks = np.array(chunks)
            for i in own:
                chunks[i] = combine(np.array(more[i], float), scale, ROWS, way)
        counts['calls'] = counts.get('calls', 0) + 1
        if counts['calls'] % 40 == 0:
            say(f"plans of {count} draws, {way}: {counts['near']} decisions, one draw: {counts['other']}; the further draws took {counts['seconds'] / max(counts['near'], 1):.1f} s for each, pauses included")
        return chunks, path

    renders.ask, policy.decide = asking, decide
