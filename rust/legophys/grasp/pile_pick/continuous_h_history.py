"""Conservative audit of numeric family mentions in shared physical-use campaign evidence."""
import collections, json, os, re, subprocess, sys
from pathlib import Path
import continuous_h as h

D=h.c.D;out=D/'outputs';inv=h.read(h.c.OUT/'future_supply_inventory_v2.json');seeds=set(inv['candidate_family_ids']);hits=collections.defaultdict(list);rx=r'(?i)(?:\bseed[_ :="-]*|"seed"\s*:\s*"?|(?<![a-z0-9])s)0*(16[3-9][0-9]|170[0-9])(?![0-9])';py=re.compile(rx); rg=rx.replace('(?<![a-z0-9])',r'\b').replace('(?![0-9])',r'\b');
if sys.argv[1:]==['history_supply_recheck_0613.json']:
 seeds={s for b in inv['batches'] if b['pool']=='piles-rust-v13-0613-list26' and b['same_four_gate_definitions'] for s in b['accepted_numeric_ids']}; assert len(seeds)==166
 rx=rx.replace('16[3-9][0-9]|170[0-9]','14[3-9][0-9]|15[0-9]{2}|16[0-2][0-9]');py=re.compile(rx)
roots=[p for p in out.iterdir() if p.is_dir() and re.search(r'day-2026|overnight|physics-|repro|traj|dense|demo|stress|survey|resettle|cross-engine|sparse|census|validation|pick|smoke|cold|pile-v13|collection-prep',p.name,re.I) and not re.search(r'entity_|-env$',p.name)]+[D/'review'/'four_cmd',D/'review'/'trajectories',D/'status'];globs=['!**/pieces/**','!**/geometry/**','!**/node_modules/**','!**/world*.json','!**/.venv/**','!**/site-packages/**','!**/.git/**','!**/target/**','!**/future_supply*','!**/history_supply*'];args=['rg','--threads','1','--no-ignore','--hidden','--color','never'];exclude=[i for g in globs for i in ('-g',g)]
def apply(path,text):
 for s in {int(x) for x in py.findall(text)}&seeds:
  if path not in hits[s]:hits[s].append(path)
for cmd in [args+exclude+['--files']+[str(r) for r in roots],args+[i for g in ['*.md','*.txt','*.json','*.jsonl','*.tsv','*.csv','*.log','*.py','*.sh','*.yaml'] for i in ('-g',g)]+exclude+['--max-filesize','32M','-H','-o','--pcre2',rx]+[str(r) for r in roots]]:
 p=subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True,errors='replace')
 for line in p.stdout:
  path,_,value=line.rstrip().partition(':');apply(path,value or path)
 if p.wait() not in (0,1):raise RuntimeError('inventory read error')
covered=set(hits);left=sorted(seeds-covered);result=dict(utc=h.now(),kind='conservative_historical_reference_audit_not_a_reservation',roots=[str(r) for r in roots],scope='entire filenames; text metadata <=32 MiB; standard allocator reservations, original manifests, smoke and frozen held-out lists checked separately; no global external ownership implied',input_candidates=sorted(seeds),any_historical_reference={s:sorted(hits[s]) for s in sorted(hits)},remaining_no_known_use=left);dest=h.c.OUT/(sys.argv[1] if len(sys.argv)==2 and re.fullmatch(r'history_supply_recheck_[0-9]+\.json',sys.argv[1]) else 'history_supply_scan.json');assert not dest.exists(), 'do not overwrite historical evidence';h.c.save(dest,result);print('REFERENCED',sorted(covered),'NO KNOWN USE',left)
