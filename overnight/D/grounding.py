"""Original command-source vs strictly retrospective supplemental coverage. Optional rendering is low priority, headroom-limited. Never invent or promote missing source entities."""
from collect import *
from label import render,render_sha
from visibility import dest_vis
from overhead_reference import one as extra
from PIL import Image
import zipfile,tempfile,io,collections
cut=datetime.datetime(2026,12,18,15,tzinfo=datetime.timezone.utc).timestamp()
def readj(p):return json.loads(p.read_text()) if p.is_file() else {}
def actual(d):
 with zipfile.ZipFile(d/'external.png.zip') as z:blob=z.read('000000.png')
 return blob,hashlib.sha256(blob).hexdigest()
def original(d,m,allow_render):
 dst=d/'source_grounding_original.json';out=readj(dst);needed=m['command'] in ('push','place');lab=readj(d/'label_receipt.json');blob,ss=actual(d);png=d/'original_command_source.png'
 if not png.exists():png.write_bytes(blob)
 assert sha(png)==ss;cal=readj(d/'camera.json');w,h=cal['width'],cal['height'];msg=(d/'label.log').read_text() if (d/'label.log').exists() else '';count=lab.get('visible_pixels');
 if count is not None:assert ss==lab['source_png_sha256']
 elif 'target not visible in initial external command image' in msg:count=0
 pkt=(d/'public_command.json');info=dict(source_camera='external',source_time_s=0.0,source_completed_ticks=0,frame_index=0,source='original_command_source.png',archive_member='external.png.zip:000000.png',source_png_sha256=ss,visible_target_pixels=count,target_grounded=None if count is None else bool(count),target_extent_note='nonzero means visible surface; 1–4 pixel examples are separately counted, not claimed recognizable',needs_destination=needed,public_packet=pkt.name if pkt.exists() else None,public_packet_sha256=sha(pkt) if pkt.exists() else None,original=True,retrospective=False,trainer_load_test=False,destination_visibility=out.get('destination_visibility') or lab.get('destination_visibility'))
 if not info['destination_visibility'] and (needed or count is None) and allow_render:
  cc=cal['external'];cfg=[*cc['lookat'],cc['distance'],cc['azimuth'],cc['elevation']];assert sha(render)==render_sha
  with tempfile.TemporaryDirectory() as td0:
   td=Path(td0);ee=dict(os.environ,FRAMES='0:1',FOLLOW='0',WRIST='0',NO_BOX='1',TINT='',TARGET_MASK_RAW=str(td/'target.bits'),VISIBLE_TABLE_BITS=str(td/'table.bits'),PUBLIC_CAMERA_JSON=str(td/'camera.json'))
   with (d/'grounding_check.log').open('a') as log:subprocess.run([sys.executable,str(Path(__file__).with_name('table_render.py')),str(d/'episode.npz'),str(td),'--size',f'{w}x{h}','--cam',','.join(map(str,cfg))],env=ee,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=140)
   assert Image.open(io.BytesIO(blob)).convert('RGB').tobytes()==(td/'frames.rgb').read_bytes();tcount=int(np.unpackbits(np.fromfile(td/'target.bits',np.uint8)).sum());assert count is None or tcount==count;info.update(visible_target_pixels=tcount,target_grounded=bool(tcount))
   if needed:
    xy=np.fromstring(m['result']['env']['GOAL'],sep=',');table=np.unpackbits(np.fromfile(td/'table.bits',np.uint8)).reshape(h,w).astype(bool);info['destination_visibility']=dest_vis(readj(td/'camera.json'),w,h,xy,.01 if m['command']=='place' else .008,table)
 if info['target_grounded'] is False:info['grounded']=False
 elif info['target_grounded'] is None or (needed and not info['destination_visibility']):info['grounded']=None
 else:info['grounded']=bool(not needed or info['destination_visibility']['grounded'])
 info['original_public_packet_consumable']=bool(info['grounded'] and info['public_packet']);info['status']='unavailable' if info['grounded'] is False else 'pending' if info['grounded'] is None else 'source_grounded';save(dst,info)
def report():
 counts=collections.Counter();rows=[]
 for mfile in sorted(root.glob('D*/manifest.json')):
  m=readj(mfile);d=mfile.parent
  if m['status']!='recorded':continue
  o=readj(d/'source_grounding_original.json');rt=readj(d/'overhead_reference/receipt.json');dv=rt.get('destination_visibility');needed=m['command'] in ('push','place');orig=o.get('grounded');retro=None if not rt or (needed and not dv) else bool(rt.get('visible_pixels',0)>0 and (not needed or dv['grounded']));key='original_grounded' if orig is True else 'only_retrospective' if orig is False and retro is True else 'neither' if orig is False and retro is False else 'original_unavailable_retro_pending' if orig is False else 'original_pending';counts[key]+=1;row=dict(id=d.name,seed=m['seed'],command=m['command'],classification=key,original=o or None,overhead=None if not rt else dict(grounded=retro,source_camera='fixed_external_overhead_640',time_s=0.0,tick=0,prospective=False,source='overhead_reference/source.png',sha256=rt['source_sha256'],visible_target_pixels=rt['visible_pixels'],destination_visibility=dv,public_packet='overhead_reference/public_command.json' if (d/'overhead_reference/public_command.json').is_file() else None));rows.append(row)
 save(root/'source_grounding.json',dict(updated=now(),counts=dict(counts),recordings=len(rows),original_1_to_4_target_pixels=sum(0<(r['original'] or {}).get('visible_target_pixels',0)<=4 for r in rows if (r['original'] or {}).get('visible_target_pixels') is not None),definition='Original means the untinted external initial observation in the actual per-trajectory export; public box reconstructed only from separately rendered visible pixels. Original and retrospective counts never combine. Destination requires at least one visible pixel and center pixel on actual table. Null = not tested, not a negative.',rows=rows))
if __name__=='__main__':
 os.nice(15);oneshot='--metadata-only' in sys.argv
 if '--original-case' in sys.argv:
  d=Path(sys.argv[sys.argv.index('--original-case')+1]);assert d.parent==root;original(d,readj(d/'manifest.json'),True);report();sys.exit()
 while time.time()<cut:
  allm=[(p.parent,readj(p)) for p in sorted(root.glob('D*/manifest.json'))];todo=[]
  for d,m in allm:
   if not readj(d/'images.json').get('actual_images'):continue
   o=readj(d/'source_grounding_original.json')
   if not o and not (d/'grounding_error.json').exists():
    try:original(d,m,False);o=readj(d/'source_grounding_original.json')
    except Exception:save(d/'grounding_error.json',dict(error=traceback.format_exc(),time=now()))
   if (o.get('visible_target_pixels') is None or (o.get('needs_destination') and not o.get('destination_visibility'))) and not (d/'grounding_error.json').exists():todo.append((0,d,m))
   if not (d/'overhead_reference/receipt.json').exists() and not (d/'overhead_reference/error.json').exists():todo.append((1 if o.get('grounded') is False else 2,d,m))
  report()
  if oneshot:break
  # Optional work only at nice priority, below 60% aggregate machine load and with >3.5 GiB spare D cgroup headroom.
  if todo and int(Path('/sys/fs/cgroup/memory.current').read_text())<2_550_000_000 and os.getloadavg()[0]<.60*len(os.sched_getaffinity(0)):
   op,d,m=min(todo,key=lambda x:(x[0],x[1].name));print('original audit' if op==0 else 'retrospective',d.name,flush=True)
   try: original(d,m,True) if op==0 else extra(d,m)
   except Exception:
    fail=d/'grounding_error.json' if op==0 else d/'overhead_reference/error.json';fail.parent.mkdir(exist_ok=True);save(fail,dict(error=traceback.format_exc(),time=now()))
  else:time.sleep(20)
