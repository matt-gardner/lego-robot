"""One low-cost FK-rendered external RGB + segmentation at prefix reset, before choosing a PLACE goal. No stepping."""
from collect import *
import tempfile,zipfile,io
from PIL import Image
from visibility import dest_vis

def measure(src,policy):
 c=policy['camera'];W=policy['width'];H=policy['height'];params=','.join(map(str,[*c['lookat'],c['distance'],c['azimuth'],c['elevation']]));script=Path(__file__).with_name('table_render.py');assert policy['source_frame']==0 and policy['source_time_s']==0
 with tempfile.TemporaryDirectory() as tmp:
  td=Path(tmp);ee=dict(os.environ,NO_BOX='1',WRIST='0',FRAMES='0:1',FOLLOW='0',TINT='',TARGET_MASK_RAW=str(td/'target.bits'),PUBLIC_CAMERA_JSON=str(td/'cal.json'),VISIBLE_TABLE_BITS=str(td/'table.bits'));subprocess.run([sys.executable,str(script),str(src),str(td),'--size',f'{W}x{H}','--cam',params],env=ee,check=True,timeout=90,stdout=subprocess.DEVNULL);rgb=(td/'frames.rgb').read_bytes();assert len(rgb)==3*W*H;mask=np.unpackbits(np.fromfile(td/'table.bits',np.uint8)).reshape(H,W).astype(bool);target=np.unpackbits(np.fromfile(td/'target.bits',np.uint8)).reshape(H,W);cam=json.loads((td/'cal.json').read_text());archive=src.parent/'external.png.zip';matched=None
  if archive.exists():
   with zipfile.ZipFile(archive) as z:matched=Image.open(io.BytesIO(z.read('000000.png'))).convert('RGB').tobytes()==rgb
   assert matched
  receipt=dict(source_rgb_raw_sha256=hashlib.sha256(rgb).hexdigest(),table_bits_sha256=sha(td/'table.bits'),object_visible_pixels=int(target.sum()),source_image_matches_previous_export=matched,width=W,height=H,calibration=cam,policy=policy,method='Original prefix frame zero only. No recoloring; separate ID pass measures source table, not a simulator point inside an occluder. Independent export must verify final source label.')
 return receipt,lambda xy:dest_vis(cam,W,H,np.asarray(xy),.010,mask)
if __name__=='__main__':
 src=Path(sys.argv[1]);m=json.loads((src.parent/'manifest.json').read_text());rec,project=measure(src,m['source_camera_policy']);print(json.dumps(dict(receipt=rec,goal=project(list(map(float,sys.argv[2:4]))))))
