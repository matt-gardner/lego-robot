"""One read-only identity snapshot for shard C's isolated runtime and visualization assets."""
import json,sys,subprocess,importlib.metadata,xml.etree.ElementTree as ET
from pathlib import Path
from shard_b_collect import c
from shard_c_collect import HERE,ROB,ID,sha,save
OUT=c.OUT;assert OUT.name=='B'
import legophys
fixture=HERE.parents[1]/'fasttests/fixtures/stack_place_3003_press.json';tree=ET.fromstring(json.loads(fixture.read_text())['compiled']['xml']);meshdir=Path(tree.find('compiler').attrib['meshdir']);files={p:sha(meshdir/p) for p in sorted({m.attrib['file'] for m in tree.findall('asset/mesh') if 'file' in m.attrib})}
assert sha(ID['wheel'])==ID['wheel_sha256'] and sha(ROB)==ID['robot_sha256'] and sha(legophys._native.__file__)==ID['native_sha256']; assert files
save(OUT/'runtime_identity.json',dict(schema='shard-b-runtime-snapshot-v1',base_commit='d31202e',original_B_recipe='1b9f325cbcd47bd0c2d5c79b846d07a01634c3a4',source_branch='helper/overnight/shard-b',source_commit_at_receipt=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),python=sys.version,versions={k:importlib.metadata.version(k) for k in ('legophys','numpy','scipy','mujoco','pillow','imageio-ffmpeg','PyOpenGL')},robot_file=str(ROB),robot_sha256=sha(ROB),wheel=ID['wheel'],wheel_sha256=sha(ID['wheel']),loaded_native_sha256=sha(legophys._native.__file__),visual_fixture=str(fixture.relative_to(HERE.parents[3])),visual_fixture_sha256=sha(fixture),visual_mesh_dir=str(meshdir),visual_asset_sha256=files,render_camera='wrist_cam rasterized on measured native q at actual observation time, NO_BOX, no TINT; external source frame fixed --cam 0.245,0,0.015,0.49,240,-53.',production_trainer_tested=False))
print('Pinned',len(files),'visual meshes; native, robot, wheel hashes matched.')
