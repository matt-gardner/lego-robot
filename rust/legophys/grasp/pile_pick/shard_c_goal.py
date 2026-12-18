"""Audit physical PLACE against its unedited pre-action public destination."""
import json
from pathlib import Path
import numpy as np
from shard_c_collect import save

def audit(row,m):
 f=row/'frozen_goal_check.json'
 if not (row/'release_height_audit.json').exists() and m.get('original_behavior_pass') and 'pile' in m:
  from shard_c_release_height import audit as report_open_height
  report_open_height(row)
 if f.exists():return json.loads(f.read_text())
 with np.load(row/'episode.npz') as d:
  r=json.loads(str(d['result'])); orig=np.array(list(map(float,r['env']['GOAL'].split(',')))); actual=d['bodies'][-1,int(d['target']),:2];final=d['goal'][:2];phase=set(d['tick_phase'].tolist()); frozen=row/'frozen_command_source.json';frozen_xy=(np.array(list(map(float,json.loads(frozen.read_text())['goal_xy'].split(',')))) if frozen.exists() else orig); assert np.array_equal(frozen_xy,orig) and np.array_equal(orig,np.array(list(map(float,m['goal_xy'].split(',')))))
  err=float(np.linalg.norm(actual-orig)*1000); shifted=not np.array_equal(final,orig) or bool(r.get('reorient_goal_moved_mm')) or any('adjusted_to_mm' in r.get(k,{}) for k in ('place_reach_planned','place_reach_held'))
  result=dict(declared_before_action_xy_m=orig.tolist(),recorded_plan_final_xy_m=final.tolist(),target_terminal_xy_m=actual.tolist(),internal_retarget=shifted,terminal_error_to_declared_mm=err,original_picked=bool(r.get('picked')),original_placed=bool(r.get('placed')),transport_place_release_executed={'transport','place','release'}<=phase,check_pass=bool(m['original_behavior_pass'] and err<=10 and not shifted and {'transport','place','release'}<=phase))
 save(f,result);return result
