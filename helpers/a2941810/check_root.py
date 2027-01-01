"""Is everything the RL run reads or writes at this root? usage: check_root.py ROOT [ORIGINAL]. With ORIGINAL, sizes must match and the run's state must be the same to the byte. Reads only, except for a small file it removes again."""
import hashlib, json, os, re, sys
from pathlib import Path
R = Path(sys.argv[1]); O = Path(sys.argv[2]) if len(sys.argv) > 2 else None; bad = []; run, sft = 'outputs/grasp-rl-1', 'data/sft'
# MANIFEST=FILE: written if it is new, with every size and the state's checksum; otherwise the place must match it.
M = Path(os.environ['MANIFEST']) if os.environ.get('MANIFEST') else None; before = json.loads(M.read_text()) if M and M.exists() else None; now = {}
def need(ok, why):
    if not ok: bad.append(why)
def same(rel):
    a = R/rel; need(a.exists(), f'missing: {rel}')
    if a.is_file(): now[rel] = a.stat().st_size
    if O and a.is_file(): need((O/rel).stat().st_size == a.stat().st_size, f'another size: {rel}')
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while b := f.read(1 << 24): h.update(b)
    return h.hexdigest()
for rel in ('data/catalog/source', 'data/piles', 'data/robot', 'data/engine', 'data/.rust-pile-flat-index.json', 'hf/hub', f'{run}/launcher-1', *(f'{run}/training/{n}' for n in ('state.pt', 'log.jsonl', 'evaluations.jsonl', 'summary.json')), 'data/collection-logs/episode-tests',
            *(f'outputs/original-entity-sft-256-k/training/{n}' for n in ('model.pt', 'metadata.json', 'entity_config.json'))): same(rel)
if (R/sft/'CURRENT.json').exists():
    rev = json.loads((R/sft/'CURRENT.json').read_text())['revision']; same(f'{sft}/CURRENT.json'); same(f'{sft}/revisions/{rev}/collection.json')
    if O: need(json.loads((O/sft/'CURRENT.json').read_text())['revision'] == rev, 'the view is an older one')
    if not (R/sft/f'indexes/{rev}-v1.json').exists(): print('note: no table for this view; the start would take 9 minutes longer')
    if (R/sft/f'revisions/{rev}/collection.json').exists():
        rows = json.loads((R/sft/f'revisions/{rev}/collection.json').read_bytes())['recordings'].values(); piles = {r['trajectory'].split('/')[0] for r in rows}; print(len(rows), 'recordings,', len(piles), 'piles in the view')
        for r in rows:
            for n in ('trajectory.json', 'motion.npz'): same(f"data/trajectories/{r['trajectory']}/{n}")
        for p in piles: same(f'data/piles/{p}/pile.json')
else: bad.append('missing: data/sft/CURRENT.json')
meta = R/'outputs/original-entity-sft-256-k/training/metadata.json'
if meta.exists():
    found = re.search(r'(models--.+?/snapshots/[0-9a-f]{40})|^([\w.-]+)/([\w.-]+)@([0-9a-f]{40})$', json.loads(meta.read_text())['source_checkpoint'])
    need(found, "the weights' base model has a name this check does not know")
    if found: same(f'hf/hub/{found[1] or f"models--{found[2]}--{found[3]}/snapshots/{found[4]}"}/model.safetensors')
if O and not bad: need(sha(R/run/'training/state.pt') == sha(O/run/'training/state.pt'), 'state.pt differs')
if M and not bad:
    now['state sha256'] = sha(R/run/'training/state.pt')
    if before is None: M.write_text(json.dumps(now)); print('manifest written,', len(now), 'entries')
    else:
        for rel in before: need(now.get(rel) == before[rel], f'not as at the stop: {rel}')
        print('compared with the manifest,', len(before), 'entries')
try: t = R/run/'training/.write-test'; t.write_text('x'); t.rename(t.with_suffix('.2')); t.with_suffix('.2').unlink()
except OSError as e: bad.append(f'cannot write: {e}')
print('ROOT', R, 'GOOD' if not bad else f'NOT READY, {len(bad)} problems', *bad[:12], sep='\n  '); sys.exit(bool(bad))
