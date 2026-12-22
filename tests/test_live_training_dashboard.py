import json
import time
from so101.live_training_dashboard import live_training


def test_entity_telemetry_only(tmp_path):
    old = tmp_path/'native-multi-photo-example'; old.mkdir()
    (old/'sync_status.json').write_text('{}')
    assert live_training(tmp_path) == {'run': None}
    run = tmp_path/'original-entity-real-b'; trainer=run/'training'; trainer.mkdir(parents=True)
    status=run/'sync_status.json'; status.write_text(json.dumps({'state':'running','heartbeat':time.time()}))
    (run/'sft_training.json').write_text(json.dumps({'status':'evaluating','dense_live':{'train_eligible_starts':100},'steps':[{'step':5,'samples_seen':5,'loss':2.8,'step_seconds':8,'data_seconds':7,'last_live_sample':{'row':'view-example','tick':234}}]}))
    bad=tmp_path/'original-entity-real-a'; bad.mkdir(); (bad/'sync_status.json').write_text(json.dumps({'state':'error','heartbeat':time.time()}))
    d=live_training(tmp_path)
    assert d['run']==run.name and d['state']=='evaluating' and not d['validation_history']
    assert d['saved_step'] is None and d['steps'][0]['epochs']==.05 and d['steps'][0]['data_s']==7
    (run/'checkpoint_receipt.json').write_text('{"step":5}')
    (trainer/'validation_history.json').write_text('[{"step":5,"mean_loss":0.4,"set_id":"entity"}]')
    assert live_training(tmp_path)['saved_step']==5 and live_training(tmp_path)['validation_history'][0]['mean_loss']==.4
    status.write_text('{"state":"running","heartbeat":1}'); (bad/'sync_status.json').unlink()
    assert live_training(tmp_path)['state']=='heartbeat stale'
    rolling = tmp_path/'original-entity-rolling-resident-cont180-example'; rolling.mkdir()
    (rolling/'sync_status.json').write_text(json.dumps({'state':'running','heartbeat':time.time()}))
    assert live_training(tmp_path)['run'] == rolling.name
    successor = tmp_path/'original-entity-all-source-rolling-example'; successor.mkdir()
    rolling.rename(tmp_path/'archived-prior')
    (successor/'sync_status.json').write_text(json.dumps({'state':'running','heartbeat':time.time()}))
    assert live_training(tmp_path)['run'] == successor.name
