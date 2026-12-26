"""With ``open_prefix`` the inputs see each other both ways; without it only the later ones see the earlier."""
import pytest
import torch
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
from torch import nn

from so101.control_model.modeling_entity_smolvla import EntityModelConfig, EntityVLAFlowMatching

SEEN, WIDTH, STEPS, ENTITIES = 6, 8, 4, 3  # 3 picture and 2 word tokens, then the arm's state.


@pytest.fixture
def prefix(monkeypatch):
    def embed_prefix(self, images, image_masks, words, word_masks, state):
        attention = torch.tensor([[0, 0, 0, 0, 0, 1]], dtype=torch.bool).expand(2, -1)
        return torch.zeros(2, SEEN, WIDTH), torch.ones(2, SEEN, dtype=torch.bool), attention

    monkeypatch.setattr(VLAFlowMatching, 'embed_prefix', embed_prefix)

    def build(**settings):
        model = EntityVLAFlowMatching.__new__(EntityVLAFlowMatching)
        nn.Module.__init__(model)
        model.entity_config = EntityModelConfig(history_steps=STEPS, **settings)
        model.history_motion_proj = nn.Sequential(nn.Linear(12, WIDTH), nn.SiLU())
        model.history_time_embedding = nn.Embedding(STEPS, WIDTH)
        model._entity_embeddings = lambda *args: torch.zeros(2, ENTITIES, WIDTH)
        used = torch.tensor([[True, True, False], [True, True, True]])
        zeros = torch.zeros(2, STEPS, 6)
        _, pad, attention, _ = model._prefix_with_entities(None, None, None, None, None, zeros, zeros, None, None, None, None, None, None, None, used)
        return pad, attention
    return build


def test_all_inputs_see_each_other_only_when_asked(prefix):
    pad, usual = prefix()
    before = make_att_2d_masks(pad, usual)[1]
    assert before[-1].all() and not before[:5, 5:].any()  # The last box sees all, picture and words see nothing after them.
    pad, opened = prefix(open_prefix=True)
    assert make_att_2d_masks(pad, opened)[1].all()


def test_an_unused_place_stays_out(prefix):
    pad, opened = prefix(open_prefix=True)
    seen = make_att_2d_masks(pad, opened)[0]
    assert not seen[:, -1].any() and not seen[-1].any() and seen[:-1, :-1].all()


def test_no_input_sees_an_action_and_the_actions_see_the_same(prefix):
    actions = 5
    found = []
    for settings in ({}, dict(open_prefix=True)):
        pad, attention = prefix(**settings)
        whole = make_att_2d_masks(torch.cat((pad, torch.ones(2, actions, dtype=torch.bool)), 1), torch.cat((attention, torch.ones(2, actions, dtype=torch.bool)), 1))
        assert not whole[:, :-actions, -actions:].any()
        found.append(whole[:, -actions:])
    assert torch.equal(*found)


def test_it_is_off_unless_asked():
    assert EntityModelConfig().open_prefix is False
