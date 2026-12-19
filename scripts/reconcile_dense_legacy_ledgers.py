"""Join named older cases by actual recording digest, without assigning behavior/admission from filenames."""
import argparse
import re
from pathlib import Path
from so101.control_model.dense_tape import read, write, sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('outputs',type=Path);p.add_argument('inventory',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    root=a.outputs; inv=read(a.inventory); existing={r['recording_sha256']:r for r in inv}
    frozen=read(root/'validation-next20-20261218/manifest.json'); seeds={int(e['seed']) for e in frozen['entries']}|{1720,1740}
    held={e[k] for e in frozen['entries'] for k in ('recording_sha256','pile_sha256','prefix_sha256') if e.get(k)}
    out=[]
    def record(rp,seed,sources,fields):
        digest=sha(rp) if rp.is_file() else None; duplicate=existing.get(digest,{})
        out.append(dict(recording=str(rp),recording_sha256=digest,seed=seed,inputs={str(s):sha(s) for s in sources},
                        original_evidence=fields,alias_in_packet_inventory=duplicate.get('id'),
                        known_holdout_match=seed in seeds or digest in held or duplicate.get('holdout_excluded',False),
                        admission='not derived; source restrictions and full family/prefix audit required'))
    for s in sorted((root/'side1723').glob('*/*.outcome.json')):
        m=read(s); prefix=s.name.removesuffix('.outcome.json'); files=[s]; seed=int(re.match(r's(\d{4})',s.parent.name)[1]); fields={k:m[k] for k in ('command','target','part','pass','grasp_pass','picked','placed','aborted') if k in m}
        for name in (prefix+'.goal_audit.json', 'endpoint_support_audit.json' if prefix=='base82_grasp' else prefix+'.endpoint_support_audit.json',prefix.replace('_grasp','')+'_export_v1/EXPORT_RECEIPT.json'):
            path=s.parent/name
            if path.is_file():
                files.append(path);doc=read(path);fields[name]={k:doc[k] for k in ('held_off_support','within_existing_goal_gate','source_sha256','static_ok','review_only','admitted','training','trainer_load_tested') if k in doc}
        record(s.with_name(prefix+'.npz'),seed,files,fields)
    d=root/'dense-four-s1750';summary=d/'SUMMARY.json'; m=read(summary)
    for cmd,x in m['commands'].items():
        files=[summary,d/'identity.json',d/x['verification']]; record(d/x['recording'],m['seed'],files,dict(command=cmd,summary_entry=x))
    case=d/'clean-push-followup/p78';s=case/'push.goal_audit.json';record(case/'push.npz',m['seed'],[s,case/'push.verify.json'],read(s))
    write(a.out,dict(scope='historical case-specific ledgers, not an independently qualified training collection',rows=out))
    print(len(out),'ledger entries;',len({v['recording_sha256'] for v in out if v['recording_sha256']}),'actual distinct recordings;',sum(v['alias_in_packet_inventory'] is not None for v in out),'packet aliases')

if __name__=='__main__':main()
