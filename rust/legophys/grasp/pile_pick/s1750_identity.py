"""Pin accepted record, binary identities and actual solver/servo/world configuration used for s1750."""
import hashlib,json,os,sys
from pathlib import Path
import legophys
import pile_pick as p

wheel=Path(sys.argv[1]); dest=Path(sys.argv[2]); sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
batch=p.PILE.parents[1]; ac=json.loads((batch/'accepted.json').read_text()); rel=p.PILE.relative_to(batch).as_posix()
record=next(r for r in ac['accepted'] if r['pile']==rel); assert len(ac['gates'])==4
w,_,pile,texts,_=p.build(); robot=json.loads(p.ROBOT.read_text()); identity=dict(pile=rel,pile_sha256=sha(p.PILE/'pile.json'),parts=len(texts),accepted_record=record,gates=ac['gates'],accepted_list_sha256=sha(batch/'accepted.json'),wheel=str(wheel),wheel_sha256=sha(wheel),loaded_native=legophys._native.__file__,native_sha256=sha(legophys._native.__file__),robot=str(p.ROBOT),robot_sha256=sha(p.ROBOT),actuators=robot['actuators'],jaw_provenance=robot['provenance']['jaw_hulls'],actual_dt=w.dt,config=legophys.CONFIG,planner_base='a3fdb98efba183e6033f242004d8521ad010094e',renderer='MuJoCo raster/kinematics only; recorded Rust rigid body poses and arm joints')
assert identity['wheel_sha256']=='284581ad2ada2ae0dd1a5f3cc214784ffa54827513f9a55622160073c0b92644'; assert identity['native_sha256']=='ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042'; assert identity['robot_sha256']=='6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176'; assert w.dt==0.002 and 'STICK_R1=1' in legophys.CONFIG and 'profile=exact' in legophys.CONFIG
dest.write_text(json.dumps(identity,indent=2)+'\n')
