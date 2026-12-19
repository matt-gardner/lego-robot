import json, tempfile, unittest
from pathlib import Path
from task_mix import choose_task


def snapshot(view,grasp,place,push):
    return dict(counts={k:dict(behavior_success=v,grounded_behavior_success=v) for k,v in zip(('view','grasp','place','push'),(view,grasp,place,push))},attempt_manifests=[])


class MixTests(unittest.TestCase):
    def test_deficits(self):
        for vals in [(23,10,3,12),(23,10,10,12),(23,10,11,12),(23,14,13,12),(23,23,23,23),(10,20,80,20)]:
            self.assertEqual(choose_task(snapshot(*vals))[0],'place')
    def test_pending_is_only_a_reservation(self):
        p=snapshot(23,23,22,23);p['attempt_manifests']=[dict(command='place',status='recorded',original_behavior_success=True,replay_energy_checked=False)]
        selected,r=choose_task(p);self.assertEqual(selected,'place');self.assertEqual(r['pending_reservations']['place'],1);self.assertEqual(r['grounded']['place'],22)
        p['attempt_manifests'][0]['replay_energy_checked']=True
        self.assertEqual(choose_task(p)[0],'place')
    def test_acquisition_miss_is_only_one_place_attempt(self):
        from place_acquire import finish_attempt
        with tempfile.TemporaryDirectory() as t:
            row=Path(t)/'I-test-held-place';prefix=row/'acquisition';prefix.mkdir(parents=True)
            finish_attempt(row,prefix,dict(private_acquisition_for=row.name,status='recorded',result=dict(grasp_pass=False)),dict(command='place',collection_intent='place'))
            r=json.loads((row/'manifest.json').read_text());self.assertEqual(r['command'],'place');self.assertEqual(r['status'],'place_acquisition_miss');self.assertFalse((row/'episode.npz').exists());self.assertEqual(len(list(Path(t).glob('I*/manifest.json'))),1)
