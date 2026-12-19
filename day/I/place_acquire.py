"""One PLACE, including its private pickup prefix. Never publish the pickup as a second command."""
import json, os, shutil, subprocess, sys
from pathlib import Path
from collect import now, save, tools


def finish_attempt(row, prefix, m, reservation):
    assert row/'acquisition' == prefix and m['private_acquisition_for'] == row.name
    assert reservation['command'] == reservation['collection_intent'] == 'place'
    def fail(status, why):
        save(row/'manifest.json', reservation | dict(status=status, stage='finished',
             held_outcome=why, acquisition_status=m['status'], generation_ended=now()))
    if m['status'] != 'recorded' or not m.get('result', {}).get('grasp_pass'):
        fail('probe_timeout' if m['status']=='probe_timeout' else 'place_acquisition_miss',
             'pickup_not_confirmed'); return
    from post import run
    from hold_support import audit
    src=prefix/'episode.npz'
    if run('s1750_motion.py',[src],prefix,'grasp_prefix_check.log'):
        fail('place_acquisition_error','motion_check_error'); return
    motion=json.loads((prefix/'episode.motion.json').read_text())
    if motion.get('from_hold_onset_through_last_observation',{}).get('jaw_frame_max_mm',100)>2:
        fail('place_acquisition_miss','unstable_named_grip'); return
    geom=audit(prefix,m)
    if not geom['passes']:
        # Same independent signed-support alternative as standalone GRASPs, without
        # exporting this motor program as a GRASP or calling it a successful PLACE.
        if geom['minimum_height_gain_all_hold_observations_mm']<=0:
            fail('place_acquisition_miss','no_positive_hold_elevation'); return
        script=Path(__file__).with_name('replay.py').resolve()
        with (prefix/'hold_support_replay.log').open('x') as log:
            try: rc=subprocess.run([sys.executable,'-u',str(script),str(src)],cwd=tools,stdout=log,stderr=subprocess.STDOUT,timeout=3600).returncode
            except subprocess.TimeoutExpired:
                fail('probe_timeout','acquisition_support_replay_timeout'); return
        proof=prefix/'native_hold_support.json'
        if rc or not proof.exists() or not json.loads(proof.read_text()).get('passes'):
            fail('place_acquisition_miss','no_exact_native_hold_proof'); return
    if shutil.disk_usage(row).free < 40e9: raise RuntimeError('disk guard')
    with (row.parent/(row.name+'.log')).open('x') as log:
        try: rc=subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('held_place.py')),str(src),str(row)],cwd=tools,stdout=log,stderr=subprocess.STDOUT,timeout=3600).returncode
        except subprocess.TimeoutExpired:
            x=json.loads((row/'manifest.json').read_text());save(row/'manifest.json',x | dict(status='probe_timeout',held_outcome='place_wall_timeout',generation_ended=now()));return
    x=json.loads((row/'manifest.json').read_text())
    if rc and x['status'] in ('generating','planning_held'):
        save(row/'manifest.json',x | dict(status='held_place_error',returncode=rc,generation_ended=now()))
