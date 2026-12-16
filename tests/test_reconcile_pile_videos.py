import importlib.util
import json
from pathlib import Path


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/reconcile_pile_videos.py"
    spec = importlib.util.spec_from_file_location("reconcile_pile_videos", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make(tmp_path, accepted, videos, rejected=()):
    run = tmp_path / "lego-canonical/piles-rust-v9-066"
    run.mkdir(parents=True)
    (run / "accepted.json").write_text(json.dumps({"accepted": [{"pile": p} for p in accepted],
                                                   "rejected_ejection": list(rejected)}))
    out = tmp_path / "outputs/piles-rust-v9-videos"
    out.mkdir(parents=True)
    (out / "locators.json").write_text(json.dumps({"videos": [
        {"pile_id": v, "visual_review": "clean"} for v in videos]}))
    return out / "locators.json"


def test_batched_run_reconciles_each_batch_without_touching_other_batches(tmp_path):
    run = tmp_path / "lego-canonical/piles-rust-v12-069-list26"
    for b, seeds in (("batch_700-739", ["seed_00700"]), ("batch_740-779", ["seed_00740"])):
        (run / b).mkdir(parents=True)
        (run / b / "accepted.json").write_text(json.dumps({"accepted": [{"pile": f"{s}/pile_0001"} for s in seeds]}))
    out = tmp_path / "outputs/piles-rust-v12-videos"
    out.mkdir(parents=True)
    (out / "locators.json").write_text(json.dumps({"videos": [
        {"pile_id": "seed_00700_pile_0001", "seed_dir": str(run / "batch_700-739/seed_00700/pile_0001")},
        {"pile_id": "seed_00701_pile_0001", "seed_dir": str(run / "batch_700-739/seed_00701/pile_0001")}]}))
    report = module().reconcile(tmp_path)
    a, b = report["piles-rust-v12-069-list26/batch_700-739"], report["piles-rust-v12-069-list26/batch_740-779"]
    assert a["withdraw"] == ["seed_00701_pile_0001"] and a["todo"] == []
    assert b["withdraw"] == [] and b["todo"] == [str(run / "batch_740-779/seed_00740/pile_0001")]


def test_diagnostic_triage_runs_under_outputs_are_reconciled(tmp_path):
    run = tmp_path / "outputs/pile-triage-f1-ecb9252-v26"
    run.mkdir(parents=True)
    (run / "accepted.json").write_text(json.dumps({"accepted": [{"pile": "seed_00500/pile_0001"}]}))
    (tmp_path / "lego-canonical").mkdir()
    (tmp_path / "outputs/pile-triage-f1-ecb9252-v26-videos").mkdir()          # own output folder is not a run
    report = module().reconcile(tmp_path)
    assert list(report) == ["pile-triage-f1-ecb9252-v26"]
    assert report["pile-triage-f1-ecb9252-v26"]["todo"] == [str(run / "seed_00500/pile_0001")]


def test_new_run_without_output_folder_lists_all_accepted(tmp_path):
    run = tmp_path / "lego-canonical/piles-rust-v10-066-list23"
    run.mkdir(parents=True)
    (run / "accepted.json").write_text(json.dumps({"accepted": [{"pile": "seed_00301/pile_0001"}]}))
    report = module().reconcile(tmp_path)["piles-rust-v10-066-list23"]
    assert report["todo"] == [str(run / "seed_00301/pile_0001")]


def test_todo_lists_unrendered_accepted_seed_piles(tmp_path):
    make(tmp_path, ["seed_00200/pile_0001", "seed_00201/pile_0001"], ["seed_00200_pile_0001"])
    report = module().reconcile(tmp_path)["piles-rust-v9-066"]
    assert report["withdraw"] == []
    assert report["todo"] == [str(tmp_path / "lego-canonical/piles-rust-v9-066/seed_00201/pile_0001")]


def test_withdraw_is_dry_run_unless_applied_and_records_ejection(tmp_path):
    rej = {"pile": "seed_00212/pile_0001", "hspeed": 1.6, "travel": 0.21, "part_hspeed": "3004p20"}
    loc = make(tmp_path, ["seed_00200/pile_0001"],
               ["seed_00200_pile_0001", "seed_00212_pile_0001", "seed_00135_failed_attempt_s135_0001"], [rej])
    mod = module()
    assert mod.reconcile(tmp_path)["piles-rust-v9-066"]["withdraw"] == ["seed_00212_pile_0001"]
    assert "withdrawn" not in json.loads(loc.read_text())["videos"][1]
    mod.reconcile(tmp_path, apply=True)
    videos = {v["pile_id"]: v for v in json.loads(loc.read_text())["videos"]}
    assert videos["seed_00212_pile_0001"]["withdrawn"] is True
    assert "3004p20 at 1.60 m/s" in videos["seed_00212_pile_0001"]["withdrawn_reason"]
    assert videos["seed_00212_pile_0001"]["visual_review"].startswith("WITHDRAWN")
    assert "withdrawn" not in videos["seed_00200_pile_0001"]
    assert "withdrawn" not in videos["seed_00135_failed_attempt_s135_0001"]  # failure renders untouched


def test_any_rejected_list_names_the_cause_and_upgrades_generic_reasons(tmp_path):
    loc = make(tmp_path, ["seed_00200/pile_0001"], ["seed_00200_pile_0001", "seed_00402_pile_0001"])
    mod = module()
    mod.reconcile(tmp_path, apply=True)                                   # no cause yet: generic reason
    v = {x["pile_id"]: x for x in json.loads(loc.read_text())["videos"]}["seed_00402_pile_0001"]
    assert v["withdrawn_reason"] == "not in accepted.json 'accepted'"
    acc = tmp_path / "lego-canonical/piles-rust-v9-066/accepted.json"
    d = json.loads(acc.read_text())
    d["rejected_post_accept"] = [{"pile": "seed_00402/pile_0001", "post_accept_worst_part": "87079px9",
                                  "post_accept_max_net_mm": 1.571}]
    acc.write_text(json.dumps(d))
    assert mod.reconcile(tmp_path, apply=True)["piles-rust-v9-066"]["withdraw"] == ["seed_00402_pile_0001"]
    v = {x["pile_id"]: x for x in json.loads(loc.read_text())["videos"]}["seed_00402_pile_0001"]
    assert "rejected_post_accept: part 87079px9 moved 1.57 mm" in v["withdrawn_reason"]
    assert mod.reconcile(tmp_path)["piles-rust-v9-066"]["withdraw"] == []  # idempotent


def test_empty_accepted_list_never_mass_withdraws_without_force(tmp_path):
    loc = make(tmp_path, [], ["pile_0001", "pile_0002"])
    mod = module()
    report = mod.reconcile(tmp_path, apply=True)["piles-rust-v9-066"]
    assert report["withdraw"] == [] and "empty" in report["skipped"]
    assert not any(v.get("withdrawn") for v in json.loads(loc.read_text())["videos"])
    assert mod.reconcile(tmp_path, apply=True, force=True)["piles-rust-v9-066"]["withdraw"] == ["pile_0001", "pile_0002"]
