"""A checkpoint finds its base model after the data have moved, whichever way it names it."""
from pathlib import Path

import pytest

pytest.importorskip('torch')
pytest.importorskip('lerobot')

from so101.control_model import modeling_entity_smolvla as modeling

REVISION = '5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
OLD = f'/Library/Gone/lego-robot-data/hf/hub/models--lerobot--smolvla_base/snapshots/{REVISION}'


@pytest.fixture
def cache(tmp_path, monkeypatch):
    hub = tmp_path / 'App Storage/lego-robot-data/hf/hub'
    snapshot = hub / 'models--lerobot--smolvla_base/snapshots' / REVISION
    snapshot.mkdir(parents=True)
    monkeypatch.setattr('huggingface_hub.constants.HF_HUB_CACHE', str(hub))
    return snapshot


def test_the_base_model_is_found_where_the_cache_is_now(cache):
    name = f'lerobot/smolvla_base@{REVISION}'
    assert modeling.portable_base(OLD) == modeling.portable_base(Path(OLD)) == modeling.portable_base(name) == modeling.portable_base(cache) == name
    assert modeling.base_model(OLD) == modeling.base_model(name) == str(cache)


def test_other_names_stay_as_they_are(cache, tmp_path):
    for name in ('lerobot/smolvla_base', str(tmp_path / 'own model'), 'fake'):
        assert modeling.portable_base(name) == modeling.base_model(name) == name


def test_what_the_cache_lacks_is_asked_for_by_name_and_revision(cache, monkeypatch):
    asked = []
    monkeypatch.setattr('huggingface_hub.snapshot_download', lambda *names, **options: asked.append((names, options)) or 'fetched')
    other = 'a' * 40
    assert modeling.base_model(OLD.replace(REVISION, other)) == 'fetched' and asked == [(('lerobot/smolvla_base',), dict(revision=other))]


def test_both_ways_of_loading_ask_for_the_present_folder(cache, monkeypatch):
    seen = []

    def configuration(folder):
        seen.append(str(folder))
        raise InterruptedError

    monkeypatch.setattr(modeling.SmolVLAConfig, 'from_pretrained', configuration)
    checkpoint = cache.parents[4] / 'weights'
    checkpoint.mkdir()
    (checkpoint / 'metadata.json').write_text(f'{{"source_checkpoint": "{OLD}", "normalization": {{}}}}')
    (checkpoint / 'entity_config.json').write_text('{}')
    for full in (False, True):
        with pytest.raises(InterruptedError):
            modeling.load_entity_checkpoint(checkpoint, 'cpu', full_state=full)
    assert seen == [str(cache)] * 2
