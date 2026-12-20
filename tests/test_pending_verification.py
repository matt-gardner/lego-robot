"""An original placement pass pending replay is not a measured pickup miss."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from refresh_resident_catalog import unconfirmed_disposition


def test_original_pass_pending_independent_check():
    row=dict(id='J-placeonly-000-1778',original_success=True,source_behavior=False,surface_task_outcome=None,source_grade_reasons=['pending_or_failed_physical_proof','awaiting_exact_replay_energy'])
    assert unconfirmed_disposition(row)==dict(status='pending_verification',role='pending_verification',expert_target=False)
    assert unconfirmed_disposition(dict(row,original_success=False))['role']=='observed_negative'
    assert unconfirmed_disposition(dict(row,surface_task_outcome=False))['role']=='observed_negative'
