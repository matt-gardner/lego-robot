"""Append-only replay provenance / observations snapshot, not an admission list."""
from collect import *
def checkpoint(name):
 assert name.replace('-','').isalnum();p=root/'progress.json';progress=json.loads(p.read_bytes());rows=[]
 for row in progress['attempt_manifests']:
  d=root/row['id'];m=json.loads((d/'manifest.json').read_text());entry={**row,'recording_sha256':m.get('recording_sha256'),'accepted_sha256':m['accepted_sha256'],'assets':{}}
  for file in ('episode.npz','check.json','episode.verify.json','native_endpoint.json','public_command.json','aligned_controls.npz','causal_history.npz','external.png.zip','wrist.png.zip','episode.mp4'):
   f=d/file
   if f.is_file():entry['assets'][file]=dict(bytes=f.stat().st_size,sha256=sha(f))
  if m['status']=='recorded':assert entry['assets']['episode.npz']['sha256']==m['recording_sha256']
  rows.append(entry)
 dest=root/'checkpoints';dest.mkdir(exist_ok=True);target=dest/(name+'.json');assert not target.exists();save(target,dict(created=now(),progress_time=progress['updated'],base=str(root),cutoff=progress['cutoff'],counts=progress['counts'],attempt_manifests=rows));print(target,sha(target))
if __name__=='__main__':checkpoint(sys.argv[1])
