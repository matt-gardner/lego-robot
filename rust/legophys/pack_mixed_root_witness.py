"""Package an ALREADY computed root as lossless numbers; never search or step."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    root=json.loads(a.root.read_text())
    assert root['actual_row_update_norm_acceptance']
    def bits(values):
        return ['f64:'+struct.pack('>d',v).hex() for v in values]
    result=dict(schema='original-mixed-root-numeric-witness-v1',
        source_packet_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
        root_report_sha256=hashlib.sha256(a.root.read_bytes()).hexdigest(),
        impulses=bits(root['trial_impulses']),
        generalized_velocity=bits(root['trial_generalized_velocity']),
        raw_per_row_projection_norm=root['final_raw_per_row_native_norm_max'],
        runtime_snapshot=False,native_first_sweep_verified=False)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('impulses','generalized_velocity')}))


if __name__=='__main__':
    main()
