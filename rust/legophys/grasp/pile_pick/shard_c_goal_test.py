"""Synthetic unit checks, never counted as recorded shard examples."""
import tempfile,json
from pathlib import Path
import numpy as np
from shard_c_goal import audit
for actual,internal,expected in [([.2,.1],[.2,.1],True),([.24,.1],[.24,.1],False),([.24,.1],[.2,.1],False)]:
 with tempfile.TemporaryDirectory() as tmp:
  row=Path(tmp);np.savez(row/'episode.npz',target=0,result=json.dumps(dict(env={'GOAL':'0.2,0.1'},picked=True,placed=True)),goal=np.r_[internal,[0,1,0,0,0]],bodies=np.array([[actual]]),tick_phase=np.array(['transport','place','release']));v=audit(row,dict(goal_xy='0.2,0.1',original_behavior_pass=True));assert v['check_pass']==expected and v['internal_retarget']==(internal!=[.2,.1]);assert audit(row,dict())==v
print('3 frozen-goal audit cases passed')
