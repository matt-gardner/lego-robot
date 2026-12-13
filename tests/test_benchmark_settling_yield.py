import json
from types import SimpleNamespace

import mujoco
import numpy as np

from so101 import benchmark_settling_yield as experiment


def test_paired_generation_reuses_exact_drop_and_measures_rejected_legacy_drift(tmp_path, monkeypatch):
    xml = """<mujoco><option gravity="0 0 0" timestep=".01"/><worldbody>
    <body name="piece"><freejoint/><geom size=".01"/></body></worldbody></mujoco>"""
    starts = []

    def drop(sim):
        sim.data.qvel[0] = .0002
        sim.plan["airborne_spawn_events"] = [{"count": 1}]

    def generate(catalog, output, *, strict_settling, **kwargs):
        model = mujoco.MjModel.from_xml_string(xml)
        sim = SimpleNamespace(model=model, data=mujoco.MjData(model), xml=xml,
                              plan={"scene_id": "s", "catalog_sha256": "c", "objects": [
                                  {"instance_id": "piece", "part_id": "p"}]})
        experiment.pile_task_generator.drop_pieces_airborne(sim)
        starts.append((sim.data.qpos.copy(), sim.data.qvel.copy(), dict(sim.plan)))
        _, _, snapshot = experiment.catalog_sim.settle_data(
            sim.model, sim.data, sim.xml, sim.plan, maximum_seconds=2., stationary_seconds=1.,
            velocity_tolerance=.001,
            stationarity_metric="displacement-envelope-v4" if strict_settling else "displacement-v3")
        output.mkdir()
        mujoco.mj_saveModel(sim.model, str(output / "model.mjb"))
        (output / "integration_state.json").write_text(json.dumps(snapshot))

    monkeypatch.setattr(experiment.pile_task_generator, "drop_pieces_airborne", drop)
    monkeypatch.setattr(experiment.pile_task_generator, "generate_scene", generate)
    result = experiment.run_case(("catalog", "model", str(tmp_path), 1, 20, 0))
    np.testing.assert_array_equal(starts[0][0], starts[1][0])
    np.testing.assert_array_equal(starts[0][1], starts[1][1])
    assert starts[0][2] == starts[1][2]
    assert result["legacy"]["admitted"]
    assert not result["strict"]["admitted"]
    assert result["strict"]["status"] == "settle_rejected"
    assert result["legacy_drift"]["maximum_translation_m"] > .0019
    group = experiment.summary(tmp_path)["groups"]["20"]
    assert group["legacy"]["pass_rate"] == 1
    assert group["strict"]["settle_attempted"] == 1
    assert group["strict"]["settle_passed"] == 0
    distribution = group["legacy_admitted_strict_settle_rejected"]
    assert distribution["pieces"] == 1
    assert distribution["pieces_above_threshold"] == {"0.0001": 1, "0.001": 1, "0.005": 0}
    assert distribution["piece_translation_quantiles_m"]["median"] > .0019
