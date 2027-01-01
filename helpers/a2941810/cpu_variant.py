import mitsuba as mi, time
print(mi.variants())
for v in ('llvm_ad_rgb','scalar_rgb'):
    try:
        mi.set_variant(v); s=mi.load_dict(mi.cornell_box()); t=time.time(); import numpy as np; x=np.array(mi.render(s,spp=16)); print(v,x.shape,round(time.time()-t,2),'s for 16 samples')
    except Exception as e: print(v,'no:',repr(e)[:200])
