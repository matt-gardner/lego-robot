"""Reserve from the separately pinned list26 fallback, never from a preliminary source."""
import fcntl,json,os,re
from datetime import datetime,timezone
from pathlib import Path
import continuous_h as h
from h_fallback_source_check import check

PIN_FILE=Path(__file__).with_name('h_fallback_source_v1.json')
def source():
 p=h.read(PIN_FILE);f=h.c.D/'lego-canonical'/p['canonical_relative_batch']/'accepted.json'; assert h.c.sha(f)==p['accepted_sha256'] and h.c.sha(h.V)==p['validation_manifest_sha256'];a=h.read(f);assert a['gates']==h.read(h.A)['gates'] and len(a['gates'])==4;return p,f,a,{int(x['pile'].split('/')[0][5:]):x for x in a['accepted']}

def reserve(number):
 c=h.c;check();pin,f,a,rows=source();out=c.OUT;hist=out/f'history_supply_recheck_{number:03d}.json';audit=h.read(hist);assert 0<=(datetime.now(timezone.utc)-datetime.fromisoformat(audit['utc'])).total_seconds()<900
 with (out/'.reservation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);dest=out/f'block-{number:03d}.json';assert number>=3 and not dest.exists() and (out/f'block-{number-1:03d}.json').exists();prev=h.read(out/f'block-{number-1:03d}.json');remaining=[s for s in prev['seeds'] if not (out/f'Hprep-place-{number-1:03d}-{s}').exists() and not (out/f'place-only-no-target-{number-1:03d}-{s}.json').exists() and not any(out.glob(f'H-c{number-1:03d}-{s}-*'))];assert len(remaining)<=4,remaining
  used,refs=h.excluded();used.update(range(1710,1950));used.update(h.read(h.V)['excluded_from_training_seeds']);
  for pat in ('**/manifest.json','**/block-*.json'):
   for path in h.DAY.glob(pat):
    m=h.read(path);s=m.get('seed');match=re.fullmatch(r'(?:seed_)?0*(\d+)',str(s));
    if match:used.add(int(match[1]))
    used.update(m.get('seeds',[]))
  seeds=sorted((set(pin['candidate_numeric_families'])&set(audit['remaining_no_known_use'])&rows.keys())-used)[:20];assert seeds,'no unclaimed fallback families'
  families=[h.verify_pile(s,rows[s],pin['source_native_sha256'],f,'list26') for s in seeds];inv={x['seed']:x for x in h.read(out/'future_supply_inventory_v2.json')['verified_candidates']};assert all(x==inv[x['seed']] for x in families)
  rec=dict(schema='continuous-H-reservation-v2',owner='H-continuous',created_utc=h.now(),family_namespace='list26',source_pin_sha256=c.sha(PIN_FILE),source_pool=f.parent.parent.name,accepted_file=str(f),accepted_sha256=c.sha(f),source_native=pin['source_native_sha256'],source_native_identity_sha256=c.sha(f.parent/'NATIVE.txt'),collector_native=c.ID['native_sha256'],wheel_sha256=c.ID['wheel_sha256'],source_gates=a['gates'],frozen_validation_sha256=c.sha(h.V),live_audit=str(hist),live_audit_sha256=c.sha(hist),previous_unopened=remaining,ownership_scope='I confirms no claims outside 1830-1949; coordinator reports no newly known conflict. Frozen holdouts, shared historical references, current daytime blocks/manifests and existing allocator exclusions rechecked.',seeds=seeds,families=families)
  tmp=dest.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(rec,indent=2)+'\n');os.link(tmp,dest);tmp.unlink();print(dest,seeds,c.sha(dest),flush=True)
if __name__=='__main__':
 import sys
 reserve(int(sys.argv[1]))
