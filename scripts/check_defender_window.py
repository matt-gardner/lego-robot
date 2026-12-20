"""Opt-in host test: failing native window against stock 1024-spp Metal reference; no model/optimizer."""
from pathlib import Path
import hashlib,json,os,zipfile
import numpy as np
from so101.control_model.dense_tape import read,write
from so101.control_model.dense_render_request import CATALOG
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.control_model.dense_render_pool import DenseRenderPool
from so101.control_model.pile_training_loader import DatasetBridge
from so101.live_dense_photo import _Library
from so101.dense_defender_tile import geometry

def main():
    from so101.control_model.dense_wrist import DenseWristScene
    libroot=Path(os.environ['SO101_LDRAW_SOURCE']);store=Path(CATALOG).parents[2]/'resident-rolling-v1';root=store/'revisions'/read(store/'CURRENT.json')['revision'];c=read(root/'collection.json');rid='I00100-s1945-b124-view'
    with zipfile.ZipFile(libroot/'complete.zip') as archive:
        lib=_Library(archive,libroot);vs,cs,xyz,uv=geometry(lib);body,_=lib.faces('s/87079s01.dat');assert len(vs)==len(body)+8;ref_uv=[[1,1369/7298],[0,0],[0,5929/7298],[1,1]];np.testing.assert_allclose(uv,ref_uv,rtol=0,atol=1e-12)
    ds=EntityTrajectoryDataset(root,50,4,normalization=read(root/'normalization.json'),excluded_sources=c['validation_segments'],wrist_rgb_provider=object(),current_rgb_only=True);idx=next(i for i,(ei,f) in enumerate(ds.samples) if ds.episodes[ei][1]['recording_id']==rid and f==21);ei,f=ds.samples[idx];src,ep,rows=ds.episodes[ei];frame=rows[f]['source_frame'];pile=c['recordings'][rid]['pile_sha256'];print('preflight',rid,src,'offset',f,'frame',frame,flush=True)
    with DenseRenderPool(nslots=1,catalog=root/'collection.json') as pool:
        bridge=DatasetBridge(ds,pool);bridge.queue_uint8=True;bridge.submit(0,1,idx,pile,12);p=bridge.receive(0,300);img=p['sample']['images'][0].permute(1,2,0).numpy();assert list(p['sample']['actions'].shape)==[50,6] and p['last']['images'][0]['fallback'] is False
    stock=DenseWristScene(Path(ep['dense_recording']),variant='metal_ad_rgb');ref=stock.render_wrist(frame);diff=np.abs(ref.astype(int)-img.astype(int));sha=lambda a:hashlib.sha256(a.tobytes()).hexdigest();report=dict(recording=rid,offset=f,frame=frame,stable_id=ep['recording_sha256']+':'+str(frame),source_DAT='81d2aad4803035149384fcd752a1f266b5c4a41c62c9a7bc438450f1e1b768e9',source_PNG='718fe533cec46098cc86b9d066aa9cbeca89a4e6e7207e010c2b6dfcea51255e',uv=uv.tolist(),body_triangles=len(body),border_triangles=8,stock_rgb_sha256=sha(ref),native_rgb_sha256=sha(img),mae=float(diff.mean()),max_diff=int(diff.max()),different_channels=int((diff>0).sum()),fallback=False,spp=1024)
    print(json.dumps(report),flush=True);assert report['mae']<.01 and report['max_diff']<=4;write(Path(__file__).resolve().parents[1]/'artifacts/resident-rolling-v1/defender-offset21.json',report)
if __name__=='__main__':main()
