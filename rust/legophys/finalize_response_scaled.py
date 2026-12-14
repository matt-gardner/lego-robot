"""Reconcile actual one-sweep native receipts; never repeats or simulates a solve."""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--search',type=Path,required=True)
    p.add_argument('--native-log',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();source=json.loads((a.search/'qualification.json').read_text())
    native={};case=None
    for line in a.native_log.read_text().splitlines():
        if line.startswith('RESPONSE_NATIVE_CASE '):case=line.split(' ',1)[1]
        if line.startswith('TARGET52_ORIGINAL_ROOT '):
            assert case is not None and case not in native
            native[case]=json.loads(line.split(' ',1)[1])
    expected={name for name,c in source['cases'].items() if c['qualified_before_actual_native_check']}
    assert set(native)==expected,(set(native),expected)
    cases={}
    for name,value in source['cases'].items():
        c=copy.deepcopy(value);checked=name in native
        c['actual_native_first_sweep_checked']=checked
        if checked:
            evidence=native[name]
            assert evidence['accepted'] and evidence['original_native_first_sweep']<=1e-6
            assert not evidence['runtime_snapshot_input'] and not evidence['world_step_or_task_outcome_claim']
            c['native_evidence']=evidence
            counts=c['work_counts'];assert counts.pop('actual_native_first_sweep_reserved')==1
            counts['actual_native_first_sweep']=1
            assert sum(counts.values())==c['work']<=256
        c['qualified']=bool(checked and c['qualified_before_actual_native_check'])
        cases[name]=c
    result=dict(plan=source['frozen_plan'],cases=cases,qualified=sum(c['qualified'] for c in cases.values()),
        total_cases=source['total_cases'],native_checked=len(native),
        aggregate_status='PASS_NUMERIC_ONLY' if all(c['qualified'] for c in cases.values()) else 'RED',
        world_integration_allowed=False,native_adoption_or_new_wheel=False,
        no_failed_case_removed=True,native_log_sha256=hashlib.sha256(a.native_log.read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))


if __name__=='__main__':main()
