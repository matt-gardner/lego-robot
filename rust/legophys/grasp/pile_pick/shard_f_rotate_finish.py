"""Finalize only a purposely deferred no-physics row after its scheduler has been stopped."""
import json,time,sys
from shard_c_collect import OUT,save
flags=[f for f in OUT.glob('F-*/not_started_for_lane_rotation.json') if json.loads((f.parent/'manifest.json').read_text())['status']=='generating'];assert len(flags)==1 and (OUT/'rotation.request').exists();row=flags[0].parent
m=json.loads((row/'manifest.json').read_text());assert m['status']=='generating' and not (row/'episode.npz').exists() and json.loads(flags[0].read_text())['physics_ticks']==0
m.update(status='generation_failed',plan_rc=0,physics_ticks=0,preflight_refusal='lane_strategy_rotation_before_world_construction',failure_reason='lane_strategy_rotation_before_world_construction');save(row/'manifest.json',m);(OUT/'rotation.request').rename(OUT/(row.name+'.rotation.completed'));print(row.name)
