"""Capture the first post-cutoff generation and verification state; final drained index is separate."""
from collect import *
def main():
 while time.time()<cut:time.sleep(min(5.,cut-time.time()))
 p=root/'generation_cutoff_receipt.json';assert not p.exists();progress=json.loads((root/'progress.json').read_text());starts=[]
 for f in sorted(root.glob('G*/manifest.json')):
  m=json.loads(f.read_text());start=datetime.datetime.fromisoformat(m['started']).timestamp();starts.append(dict(id=m['attempt_id'],seed=m['seed'],command=m['command'],start=m['started'],status=m['status'],manifest=str(f.relative_to(root)),at_or_before_cutoff=start<=cut))
 receipt=dict(observed=now(),cutoff='2026-12-18T15:00:00Z',meaning='Fixed generation-start inventory plus most recent live aggregation; in-flight verification/rendering counts are provisional, not a drain or final stable checksum.',all_started_by_cutoff=all(x['at_or_before_cutoff'] for x in starts),attempt_starts=starts,progress_as_of=progress['updated'],counts=progress['counts'],supplemental_behavior=progress['supplemental_behavior']);save(p,receipt);assert receipt['all_started_by_cutoff'];print(p,len(starts),flush=True)
if __name__=='__main__':main()
