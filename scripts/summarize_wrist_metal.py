"""Summarize one completed bench_dense_metal.py JSONL receipt, offline (stdlib only).

Reject partial/mismatched receipts. Do not equate exact A/B parity with a speedup,
ignore stock nondeterminism, or substitute SFT renderer preparation for online latency.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def require(value, message):
    if not value:
        raise ValueError(message)


def disk_witness(r):
    roles = r['labels']['command_roles']
    require(roles.count('destination')==1 and len(r['projected_disk'])==1,'invalid destination role/disk')
    slot = roles.index('destination')
    projected = r['projected_disk'][0][1]
    visible = r['masks'][slot][1]
    blocked = r['blocked_disk_pixels']
    require(0<=visible<=projected and blocked==projected-visible,'inconsistent destination occlusion counts')
    require(bool(r['labels']['command_visibility'][slot])==(visible>0),'destination visibility disagrees with mask')
    return dict(frame=r['frame'],projected_pixels=projected,visible_pixels=visible,blocked_pixels=blocked)


def summarize(rows):
    header, done = rows[0], rows[-1]
    require(done.get('comparison_complete') is True, 'incomplete receipt')
    require((header['variant'],header['mitsuba'],header['samples'],header['pass_spp'],header['image_wh'])
            == ('metal_ad_rgb','3.9.1',1024,256,[320,240]), 'wrong backend/profile')
    ref, arms, latency, baseline_labels = None, [], [], {}
    for rep, arm in enumerate(header['order']):
        rr = [r for r in rows if r.get('rep') == rep]
        require(rr and all(r['arm'] == arm for r in rr), 'missing or wrong arm')
        builds = [r for r in rr if 'build_s' in r]
        windows = [r for r in rr if 'instrumented_window_wall_s' in r]
        require(len(builds)==len(windows)==1, 'incomplete or duplicate arm boundaries')
        win = windows[0]
        rgb = [r for r in rr if r.get('kind')=='rgb']
        lab = [r for r in rr if r.get('kind')=='label']
        rf, lf = [r['frame'] for r in rgb], [r['frame'] for r in lab]
        mode = header['mode']
        if mode in ('labels','sft'):
            require(len(lf)==51 and lf==list(range(lf[0],lf[0]+51)), 'broken label horizon')
            require(rf==(list(range(lf[0]-3,lf[0]+1)) if mode=='sft' else []), 'broken SFT history')
        else:
            require(mode=='online' and rgb and not lab, 'online stream missing or contaminated by labels')
            require(all(b['frame']==a['frame']+a['advance'] for a,b in zip(rgb,rgb[1:])), 'unmatched causal advance')
        poses = [(r['frame'],r['pose']) for r in rgb]
        require(len({tuple(pose) for _,pose in poses})==len(poses), 'repeated pose')
        identity = (poses,lf)
        if ref is None:
            ref = identity
        require(ref==identity, 'A/B did not measure identical moving poses')
        times = [r['frame_e2e_s'] for r in rgb]
        arm_summary = dict(rep=rep, arm=arm, build_s=builds[0]['build_s'], mesh_exact=win['mesh_exact'],
                           window_wall_s=win['instrumented_window_wall_s'], including_build_s=win['window_including_build_s'],
                           current_and_future_labels=len(lab), label_update_s=sum(r['update_s'] for r in lab),
                           label_rays_and_boxes_s=sum(r['ray_box_s'] for r in lab),
                           changed_label_frames=[r['frame'] for r in lab if not r['exact']],
                           rss_process_highwater_bytes=win['memory']['process_peak_rss_bytes'],
                           rgb_frames=[{k:r[k] for k in ('frame','frame_e2e_s','update_s','trace_film_s',
                                       'readback_conversion_remainder_s','different_channels','max_code','mae','sha')} for r in rgb])
        changes, partial = [], []
        for r in lab:
            first = baseline_labels.setdefault(r['frame'],r)
            same = (r['masks']==first['masks'] and r['labels']==first['labels'] and
                    r.get('projected_disk')==first.get('projected_disk'))
            require(same==r['exact'], 'per-frame label equality disagrees with raw masks/fields')
            if not same:
                changes.append(dict(frame=r['frame'], baseline_masks=first['masks'], compared_masks=r['masks'],
                                    differing_label_fields=[k for k in first['labels'] if first['labels'][k]!=r['labels'][k]]))
            if r.get('projected_disk'):
                witness = disk_witness(r)
                if 0 < witness['blocked_pixels'] < witness['projected_pixels']:
                    partial.append(witness)
        witness_rows = [r for r in rr if 'partially_occluded_destination_frames' in r]
        if witness_rows:
            require(len(witness_rows)==1 and witness_rows[0]['partially_occluded_destination_frames']==[w['frame'] for w in partial],
                    'partial occlusion frame list disagrees with raw projected/visible counts')
        arm_summary['partial_occlusion_count'] = len(partial)
        arm_summary['most_occluded_visible_destination'] = max(partial, key=lambda w:w['blocked_pixels']/w['projected_pixels'],default=None)
        arm_summary['label_differences'] = changes
        if times:
            arm_summary.update(first_rgb_s=times[0], subsequent_rgb_median_s=median(times[1:]) if len(times)>1 else None,
                               rgb_total_s=sum(times))
        arms.append(arm_summary)
        latency.append(times)
    stock = [k for k,a in enumerate(arms) if a['arm']=='A']
    frame_contrasts = []
    for k, arm in enumerate(arms):
        if arm['arm']!='B' or len(stock)<2:
            continue
        for i, t in enumerate(latency[k]):
            base = [latency[s][i] for s in stock]
            lo,hi = min(base),max(base)
            delta = median(base)-t
            # Diagnostic of the measured repeats, not a significance test. An
            # effect smaller than their full spread is explicitly inconclusive.
            verdict = ('inconclusive: within stock variation' if abs(delta)<=hi-lo or lo<=t<=hi else
                       'faster than observed repeat variation' if t<lo else 'slower than observed repeat variation')
            frame_contrasts.append(dict(frame=arm['rgb_frames'][i]['frame'],baseline_range_s=[lo,hi],
                                        candidate_s=t,median_baseline_minus_candidate_s=delta,comparison=verdict))
    return dict(git_sha=header['git_sha'],episode_sha=header['episode_sha'],mode=header['mode'],
                order=header['order'],exact_gate=done['all_exact'],arms=arms,matched_rgb_contrasts=frame_contrasts,
                repeatability_available=len(stock)>1,
                caveat='Single-run differences without repeated stock arms do not establish separation from baseline variation.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipt',type=Path)
    args = p.parse_args()
    raw = args.receipt.read_bytes()
    rows = [json.loads(s) for s in raw.splitlines() if s.lstrip().startswith(b'{')]
    require(len(rows)>=3,'missing JSON records')
    print(json.dumps(dict(receipt_sha256=hashlib.sha256(raw).hexdigest(),**summarize(rows)),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
