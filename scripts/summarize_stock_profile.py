"""Offline audit of stock native wrist attribution; never labels wall residual as graph prep."""
import argparse
import json
from pathlib import Path
from statistics import median


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    lines=[json.loads(s) for s in path.read_text().splitlines() if s.lstrip().startswith('{')]
    require(lines and lines[-1].get('complete') is True, f'{path}: partial')
    h=lines[0]
    require((h['variant'],h['image_wh'],h['spp'],h['pass_spp'])==('metal_ad_rgb',[320,240],1024,256), 'wrong profile')
    frames=[r for r in lines if 'ordinal' in r]
    require([r['ordinal'] for r in frames]==[0,1,2], 'missing/duplicate frames')
    require(all(b['frame']==a['frame']+a['advance'] for a,b in zip(frames,frames[1:])), 'noncausal pose sequence')
    require(len({tuple(r['pose_sha']) for r in frames})==3, 'not moving')
    return h,frames


def audit(files):
    ref=None
    result={}
    for path in files:
        h,frames=load(path)
        key=(h['source'],h['episode_sha'],h['rig_sha'],h['profile_sha'],[(r['frame'],r['seed'],r['pose_sha']) for r in frames])
        if ref is None:
            ref=key
        require(ref==key, 'mismatched source/settings/poses')
        span=[]
        for f in frames:
            p=f['phases']; call=p['mi_render_inclusive']; k=f['kernels']; profiled=h['mode']=='history'
            require(bool(k)==profiled, 'no profiled kernels or instrumentation leaked into plain arm')
            v=dict(frame=f['frame'],rgb_wall_s=f['rgb_call']['wall_s'],mi_render_wall_s=call['wall_s'],
                   mi_render_main_cpu_s=call['main_thread_cpu_s'],mi_render_process_cpu_s=call['process_cpu_s'],
                   post_return_eval_s=p['post_return_eval']['wall_s'],post_return_flush_s=p['post_return_flush']['wall_s'],
                   post_return_wait_s=p['post_return_sync']['wall_s'],pose_update_s=p['pose_update']['wall_s'],
                   rgb_conversion_and_wrapper_remainder_s=f['rgb_call']['wall_s']-sum(p[k]['wall_s'] for k in ('mi_render_inclusive','post_return_eval','post_return_flush','post_return_sync')))
            if profiled:
                jit=[r for r in k if r['type']=='JIT']
                require(jit and min(r['device_buffer_ms'] for r in k)>=0, 'unusable device events')
                device=sum(r['device_buffer_ms'] for r in k)/1000
                require(device>0,'unavailable Metal GPU timestamps')
                v.update(command_buffers=len(k),jit_launches=len(jit),jit_cache_hits=sum(r['cache_hit'] for r in jit),
                         unique_jit_hashes=len({r['hash'] for r in jit}),device_buffer_span_sum_s=device,
                         device_span_intersection_containing_fused_kernels_s=sum(r['device_buffer_ms'] for r in jit if r['ir_contains_intersection'])/1000,
                         codegen_counter_s=sum(r['codegen_ms'] for r in jit)/1000,
                         backend_compile_counter_s=sum(r['compile_ms'] for r in jit)/1000)
            span.append(v)
        require(h['mode'] not in result, 'duplicate mode')
        result[h['mode']]=span
    require('plain' in result and 'history' in result,'need plain and history arms')
    result['history_minus_plain_mi_render_s']=[b['mi_render_wall_s']-a['mi_render_wall_s'] for a,b in zip(result['plain'],result['history'])]
    result['warm_median']={m:{k:median(f[k] for f in rows[1:]) for k in rows[0] if k.endswith('_s')} for m,rows in result.items() if m in ('plain','history','stacks')}
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipts',nargs='+',type=Path)
    print(json.dumps(audit(p.parse_args().receipts),indent=2,allow_nan=False))
