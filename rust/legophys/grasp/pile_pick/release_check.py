"""Post-release check for scripted pick/place (coordinator, impacts s73: a released part stayed wedged in a V on the
fixed-jaw finger by friction and the retract carried it home - physical, planner-side).

release_clear(...) runs after the jaws have opened and BEFORE the retract:
  (a) if no arm link touches the target -> outcome "clear";
  (b) else: open fully, move the grasp site `away_mm` horizontally away from the target (direction: fixed finger link
      4 -> target, reversed) and shake `shake_mm` side to side `shakes` times, then recheck; up to `tries` times;
  (c) outcome "cleared_after_away" or "stuck_on_finger" (never a silent success/failure), with the links in contact.
Arguments are callbacks so the same logic serves grasp_stress.py (go()) and pp_record.py (SmoothServo).
  w            World
  target_body  0-based dynamic body index of the released part (arm_contacts reports body index + 1)
  move(q6, s)  command joint goal q6 (gripper included) and run s seconds
  ik(pos, q6)  -> 5 arm joints for grasp-site position pos (m) at the fixed heading, or None
  site()       -> current grasp-site xyz (m)
  q_cmd        current commanded 6-vector (after the opening)
  grip_open    gripper angle to open to (its upper limit)
"""
import numpy as np


def touching_links(w, target_body):
    return sorted({int(l) for l, b, _d in w.arm_contacts() if int(b) == target_body + 1})


def release_clear(w, target_body, move, ik, site, q_cmd, grip_open, away_mm=4.0, shake_mm=1.0, shakes=3, tries=2,
                  away_dir=None, seg_s=0.25, lift_mm=0.0):
    """away_dir: optional () -> world xy unit vector (z=0) along the jaw axis moving the fixed finger off the part
    (jaw_dir.fixed_finger_away); None keeps the legacy finger-link-origin -> target direction.
    seg_s: seconds per path segment.  lift_mm: if still touching after the tries, one final slow diagonal move of
    away_mm further along the away direction while rising lift_mm (instead of a straight-up retract dragging the part)."""
    rep = {"links_after_release": touching_links(w, target_body), "tries": []}
    if not rep["links_after_release"]:
        rep["outcome"] = "clear"
        return rep, np.asarray(q_cmd, float)
    q = np.asarray(q_cmd, float).copy()
    q[5] = grip_open
    move(q, 0.4)                                                    # open fully first
    for k in range(tries):
        links = touching_links(w, target_body)
        if not links:
            break
        dj = away_dir() if away_dir is not None else None
        if dj is not None:
            d = np.asarray(dj, float)[:2]
        else:
            p_t = np.asarray(w.poses()[target_body][:3])
            p_f = np.asarray(w.arm_poses()[4][:3])                  # fixed-jaw link
            d = p_f[:2] - p_t[:2]
            d = d / max(np.linalg.norm(d), 1e-9)                    # away from the target, finger side
        s0 = np.asarray(site())
        side = np.array([-d[1], d[0]])
        path = [s0 + np.r_[d * away_mm * 1e-3, 0.]]
        for j in range(shakes):
            sg = 1. if j % 2 == 0 else -1.
            path.append(path[0] + np.r_[side * sg * shake_mm * 1e-3, 0.])
        path.append(path[0])
        for pos in path:
            a = ik(pos, q)
            if a is None:
                break
            q = np.r_[np.asarray(a)[:5], grip_open]
            move(q, seg_s)
        rep["tries"].append({"links_before": links, "away_dir_xy": d.tolist(),
                             "links_after": touching_links(w, target_body)})
    still = touching_links(w, target_body)
    if still and lift_mm > 0 and rep["tries"]:
        d = np.asarray(rep["tries"][-1]["away_dir_xy"], float)
        pos = np.asarray(site()) + np.r_[d * away_mm * 1e-3, lift_mm * 1e-3]
        a = ik(pos, q)
        if a is not None:
            q = np.r_[np.asarray(a)[:5], grip_open]
            move(q, 3 * seg_s)
            rep["diagonal_exit"] = {"away_mm": away_mm, "lift_mm": lift_mm,
                                    "links_after": touching_links(w, target_body)}
            if not rep["diagonal_exit"]["links_after"]:
                rep["outcome"] = "cleared_after_diagonal"
                rep["links_final"] = []
                return rep, q
        still = touching_links(w, target_body)
    rep["outcome"] = "stuck_on_finger" if still else "cleared_after_away"
    rep["links_final"] = still
    return rep, q
