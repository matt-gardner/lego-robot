"""Read-only pin/geometry check, never starts a world, claims a family or writes an attempt."""
import json
from pathlib import Path
import continuous_h as h


def check():
    p = h.read(Path(__file__).with_name('h_fallback_source_v1.json'))
    root = h.c.D/'lego-canonical'/p['canonical_relative_batch']
    files = [(root/'accepted.json','accepted_sha256'),(root/'NATIVE.txt','source_native_identity_sha256'),(h.V,'validation_manifest_sha256'),(h.c.OUT/'future_supply_inventory_v2.json','inventory_v2_sha256'),(h.c.OUT/'history_supply_scan.json','history_audit_sha256'),(Path(h.c.legophys._native.__file__),'collector_native_sha256'),(Path(h.c.ID['wheel']),'collector_wheel_sha256')]
    for path,key in files:
        if h.c.sha(path)!=p[key]: raise ValueError(f'pin mismatch: {path}')
    seeds=p['candidate_numeric_families']; hist=h.read(files[4][0]); inv=h.read(files[3][0]); a=h.read(files[0][0]); rows={int(x['pile'].split('/')[0][5:]):x for x in a['accepted']}
    assert seeds==hist['remaining_no_known_use'] and set(seeds)<=set(rows) and len(set(seeds))==len(seeds)==27
    assert a['post_accept_native_sha256']==p['source_native_sha256'] and a['gates']==h.read(h.A)['gates'] and len(a['gates'])==4
    verified={x['seed']:x for x in inv['verified_candidates']}
    for s in seeds:
        src=verified[s]; pile=root/rows[s]['pile']; assert str(pile)==src['pile'] and src['family']==f"{p['family_namespace']}:seed_{s:05d}" and src['catalog_sha256']==p['catalog_sha256'] and h.c.sha(pile/'pile.json')==src['pile_sha256']
    # First/last candidates only: use the real collector geometry loader/chooser without control ticks.
    for s in (min(seeds),max(seeds)):
        pile=root/rows[s]['pile']; grasp=h.c.one(0,0,s,pile,rows[s],p['accepted_sha256'],'grasp','unused-fallback-probe','upright',True); push=h.c.one(0,0,s,pile,rows[s],p['accepted_sha256'],'push','unused-fallback-probe',True,True)
        assert grasp or push; print(s,'upright targets',len(grasp),'push targets',len(push))
    print('27 source pins checked; geometry only, not ownership or physical launch eligibility')

if __name__=='__main__': check()
