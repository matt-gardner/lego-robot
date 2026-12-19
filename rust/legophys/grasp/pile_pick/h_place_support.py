"""Prospective PLACE v4. Terminal overlaps are diagnostics; rest support comes from signed native impulse."""
import math
from h_place_endpoint import assess as assess_v3

RULE='H-place-v4-postwithdrawal-signed-support'

def target_static_vertical_ns(pairs, target_body_id):
    total=0.
    for r in pairs:
        a,b=r['a'],r['b']; z=r['impulse_on_b_world_ns'][2]
        if a['kind']=='static' and b['kind']=='pile' and b['body_id']==target_body_id:total+=z
        elif b['kind']=='static' and a['kind']=='pile' and a['body_id']==target_body_id:total-=z
    return total

def assess(rest_poses,xy_error_mm,height_mm,face_deg,opened,withdrawn,arm_links,table_contact,*,rest_static_ns,expected_ticks):
    base=assess_v3(rest_poses,xy_error_mm,height_mm,face_deg,opened,withdrawn,arm_links,table_contact)
    gates=base['gates'].copy();overlap=gates.pop('table_contact');trace=list(rest_static_ns) if rest_static_ns is not None else []
    valid=expected_ticks>0 and len(trace)==expected_ticks and all(math.isfinite(x) for x in trace)
    net=math.fsum(trace) if valid else None;gates['signed_static_rest_support']=valid and net>0
    return dict(base,rule=RULE,gates=gates,passed=all(gates.values()),terminal_table_overlap=overlap,rest_support_complete=valid,rest_support_ticks=len(trace),rest_static_upward_net_Ns=net)
