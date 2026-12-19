import json
from so101.control_model.dense_tape import KIND, sha, starts, write
from so101.control_model.simulation_dataset import EntityTrajectoryDataset


def test_episode_indices_partition_only_eligible_starts(tmp_path):
    paths = []
    for size in (58, 65):
        path = tmp_path / str(size)
        path.mkdir()
        rows = [dict(tick=i, source_frame=i, state=[0]*6, action=[1]*6,
                     command_roles=['object'], prior_valid=i>0) for i in range(size)]
        (path/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        write(path/'episode.json', dict(task='view', eligible_starts=len(starts(rows,4,50)),
                                        frames_sha256=sha(path/'frames.jsonl')))
        paths.append(str(path))
    write(tmp_path/'collection.json', dict(kind=KIND, successful_episodes=paths))
    ds = EntityTrajectoryDataset(tmp_path, 50, 4, wrist_rgb_provider=object())
    assert list(map(len, ds.episode_sample_indices)) == [4,11]
    assert [i for group in ds.episode_sample_indices for i in group] == list(range(len(ds)))
    for episode, group in enumerate(ds.episode_sample_indices):
        assert all(ds.samples[i][0] == episode for i in group)
