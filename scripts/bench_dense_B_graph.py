"""One fixed source, baseline vs packed B path; no trainer or disk rasters.

Reproduce B's 16-spp dispatch, 1024 total, path depth, precision and RGB readback.
`--warm` repeats each synchronized trace (bypassing the frozen-source memo).
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import drjit as dr
import mitsuba as mi
import numpy as np
from so101.live_dense_photo import RecordedPhotoRenderer


def main():
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('receipt',type=Path);p.add_argument('--variant',choices=['llvm_ad_rgb','metal_ad_rgb'],default='llvm_ad_rgb');p.add_argument('--pass-spp',type=int,default=16);p.add_argument('--warm',action='store_true');p.add_argument('--mode',choices=['both','packed','baseline'],default='both');a=p.parse_args()
    result={'comparison_base':'bf32a34','variant':a.variant,'episode':a.episode.name,'samples':1024,'pass_spp':a.pass_spp,'mitsuba':mi.__version__,'drjit':dr.__version__,'runs':[]}; images=[]
    def save():
        tmp=a.receipt.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(a.receipt)
    for mode in (('baseline','packed') if a.mode=='both' else [a.mode]):
        os.environ['SO101_PACK_GEOMETRY']=str(int(mode=='packed'));os.environ['SO101_PASS_SPP']=str(a.pass_spp)
        t=time.monotonic();r=RecordedPhotoRenderer.open(a.episode,variant=a.variant);dr.sync_thread()
        entry={'mode':mode,'setup_s':time.monotonic()-t,'top_shapes':len(r._sc.shapes()),'target':r.grounding,'command':r.command,'calls':[]};result['runs'].append(entry);save();print('open',mode,entry['setup_s'],entry['top_shapes'],flush=True)
        for rep in range(1+int(a.warm)):
            # Same high-level trace and readback boundary as B's TimedRenderer.
            dr.kernel_history_clear();t=time.monotonic();host=time.thread_time()
            with dr.scoped_set_flag(dr.JitFlag.KernelHistory,True):
                pix=mi.render(r._sc,sensor=r._sensor,spp=1024,seed=r._profile['seed']);dr.eval(pix);dr.sync_thread()
            trace=time.monotonic()-t;thread=time.thread_time()-host;t=time.monotonic();im=np.array(mi.Bitmap(pix*r._profile['exposure_gain']).convert(mi.Bitmap.PixelFormat.RGB,mi.Struct.Type.UInt8,srgb_gamma=True),copy=True);read=time.monotonic()-t; kernels=dr.kernel_history()
            rec={'rep':rep,'trace_sync_s':trace,'caller_cpu_s':thread,'rgb_read_s':read,'rgb_sha256':hashlib.sha256(im.tobytes()).hexdigest(),'kernel_launches':len(kernels),'jit_distinct_hashes':len({k['hash'] for k in kernels if 'hash' in k}),'in_memory_hits':sum(bool(k.get('cache_hit')) for k in kernels),'disk_hits':sum(bool(k.get('cache_disk')) for k in kernels)}
            for k in ('execution_time','codegen_time','backend_time'):rec[k+'_sum_ms']=sum(v.get(k,0) for v in kernels)
            entry['calls'].append(rec);save();print(mode,rec,flush=True)
            if rep==0:images.append(im)
            del kernels,pix
        del r;gc.collect()
    if len(images)==2:
        diff=np.abs(images[0].astype(int)-images[1]); result['rgb_difference']={'mean_abs_8bit':float(diff.mean()),'p99':float(np.quantile(diff,.99)),'p999':float(np.quantile(diff,.999)),'max':int(diff.max())}
        result['identical_grounding']=result['runs'][0]['target']==result['runs'][1]['target'];result['identical_command']=result['runs'][0]['command']==result['runs'][1]['command'];save()
        assert result['identical_grounding'] and result['identical_command']


if __name__=='__main__':main()
