import json
from so101.live_training_dashboard import live_training


def test_reports_lineage_checkpoint_heartbeat_and_paired_losses(tmp_path):
    assert live_training(tmp_path) == {'run': None}
    run = tmp_path/'native-multi-photo-example'
    evidence = run/'evidence'
    evidence.mkdir(parents=True)
    (run/'sync_status.json').write_text('{"state":"running","heartbeat":1}')
    (run/'live_input_training.json').write_text(json.dumps({'steps':[{'step':59,'loss':0.5}], 'resume':{'imported_optimizer_steps':57}}))
    data = live_training(tmp_path)
    assert data['state'] == 'heartbeat stale'
    assert data['saved_step'] == 57 and data['steps'][-1]['step'] == 59
    assert data['paired'] == []
    (evidence/'latest.json').write_text('{"step":58}')
    (evidence/'paired_evaluation.json').write_text('[{"before":0.6,"after":0.4,"row":"held-out"}]')
    data = live_training(tmp_path)
    assert data['saved_step'] == 58 and data['paired'][0]['after'] == 0.4
