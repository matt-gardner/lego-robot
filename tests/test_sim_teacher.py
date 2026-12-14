import json

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("copilot")

from so101.sim_skills import PinholeView, disturbance_metrics, jerk_metrics  # noqa: E402
from so101.sim_teacher import TeacherBudget, summarize  # noqa: E402


def test_pinhole_round_trip():
    view = PinholeView(np.array([.2, 0., .5]), np.array([0., 1., 0.]), np.array([-1., 0., 0.]),
                       np.array([0., 0., -1.]), 45., 640, 480)
    point = np.array([.25, .03, .01])
    u, v = view.project(point)
    assert np.allclose(view.ray_to_plane(u, v, .01), point, atol=1e-9)


def test_jerk_is_zero_for_constant_velocity_and_detects_steps():
    ramp = np.outer(np.arange(10), np.ones(6))
    assert jerk_metrics(ramp, 10.)["max_deg_s3"] == 0
    ramp[5:, 0] += 1.
    assert jerk_metrics(ramp, 10.)["max_deg_s3"] == pytest.approx(2000.)
    assert jerk_metrics(ramp[:3], 10.)["rms_deg_s3"] is None


def test_disturbance_excludes_target():
    initial = {"t": [0, 0, 0], "a": [0, 0, 0], "b": [1, 0, 0]}
    final = {"t": [0, 0, 1], "a": [0, .01, 0], "b": [1, .001, 0]}
    metrics = disturbance_metrics(initial, final, "t")
    assert metrics["other_pieces"] == 2 and metrics["moved_over_threshold"] == 1
    assert metrics["most_moved"][0] == "a"


def test_held_diagnostics_flags_wrong_piece(monkeypatch):
    import so101.sim_skills as skills

    class Sim:
        native = None

        def position(self, name):
            return np.array({"t": [0, 0, .001], "a": [0, 0, .07], "b": [0, 0, 0]}[name])

    monkeypatch.setattr(skills, "target_contact_state",
                        lambda native, name: {"bilateral_grip": name == "a"})
    initial = {"t": [0, 0, 0], "a": [0, 0, 0], "b": [0, 0, 0]}
    result = skills.held_diagnostics(Sim(), initial, "t")
    assert result == {"held_pieces": [{"instance": "a", "lift_m": .07}], "held_wrong_piece": True}
    assert skills.held_diagnostics(Sim(), initial, "a")["held_wrong_piece"] is False


def test_draw_role_box_marks_visible_and_missing_targets():
    from so101.sim_skills import draw_role_box
    image = np.zeros((480, 640, 3), np.uint8)
    draw_role_box(image, "object", {"visible": True, "center_px": [320, 240], "long_side_px": 60,
                                    "short_side_px": 20, "long_axis_angle_deg_image": 30})
    assert (image[200:280, 280:360] == (255, 0, 255)).all(axis=2).any()
    missing = np.zeros_like(image)
    draw_role_box(missing, "object", {"visible": False})
    assert missing[440:, 400:].any() and not missing[:400].any()


def test_overlay_cameras_limits_target_box_to_selected_views():
    from so101.sim_skills import SkillArm
    arm = object.__new__(SkillArm)
    arm.overlay, arm.overlay_cameras = [("object", "t")], {"overview"}
    arm.render = lambda name: np.zeros((480, 640, 3), np.uint8)
    arm.tool_pose = lambda: {"position_m": [0., 0., 0.]}
    arm.pinhole = lambda name: type("V", (), {"project": lambda self, point: (320., 240.)})()
    seen = []
    arm.entity_box = lambda name, entity: seen.append(name) or {"visible": False}
    arm.annotated_jpeg("overview")
    arm.annotated_jpeg("closeup")
    assert seen == ["overview"]


def test_budget_bounds():
    TeacherBudget().validate()
    with pytest.raises(ValueError):
        TeacherBudget(max_motions=500).validate()


def test_summarize_groups_runs(tmp_path):
    for producer, run in (("scripted", "scripted"), ("lm_teacher", "teacher-m")):
        directory = tmp_path / "pile_0001__brick_0" / run
        directory.mkdir(parents=True)
        report = {"spec": "pile_0001:brick_0", "producer": producer, "outcome": "failed",
                  "graded": {"success": False}, "metrics": {}, "target": "brick_0",
                  "task_id": "x", "task": "Grasp", "duration": 1.}
        if producer == "lm_teacher":
            report.update(teacher_claim={"claimed_outcome": "holding_target"}, usage={"cost": 1},
                          budget={"model": "m"}, segments=[{"tool": "move_to"}])
        (directory / "episode.json").write_text(json.dumps(report))
    comparison = summarize(tmp_path)
    runs = comparison["tasks"][0]["runs"]
    assert set(runs) == {"scripted", "teacher-m"}
    assert runs["teacher-m"]["teacher_claim"]["claimed_outcome"] == "holding_target"
    assert runs["teacher-m"]["video"] == "pile_0001__brick_0/teacher-m/video.mp4"
