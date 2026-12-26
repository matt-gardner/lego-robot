"""The image parts can be opened: full precision, the rest as before, an optimizer of their own that a saved run continues."""
import pytest
import torch
from torch import nn

from so101.control_model.image_parts import ImageTraining, image_parts, open_image_parts


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x, mask=None):
        return x + self.linear(x)


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(Layer() for _ in range(3))
        self.post_layernorm = nn.LayerNorm(4)

    def forward(self, x):
        for layer in self.encoder.layers:
            x = layer(x, mask=None)
        return self.post_layernorm(x)


def policy():
    torch.manual_seed(0)
    vlm = nn.Module()
    vlm.vision_model, vlm.connector, vlm.text_model = Vision(), nn.Linear(4, 4), nn.Linear(4, 4)
    vlm.to(torch.bfloat16).requires_grad_(False)
    both = nn.Module()
    both.vlm, both.get_vlm_model = vlm, lambda: vlm
    model = nn.Module()
    model.vlm_with_expert = both
    whole = nn.Module()
    whole.model = model
    whole.head = nn.Linear(4, 1)
    return whole, lambda x: vlm.text_model(vlm.connector(vlm.vision_model(x.to(torch.bfloat16))))


@pytest.mark.parametrize('layers, count', [(0, 2), (2, 8)])
def test_only_the_chosen_parts_are_open_and_the_gradient_reaches_all_of_them(layers, count):
    whole, run = policy()
    x = torch.randn(3, 4)
    before = run(x)
    own = open_image_parts(whole.model, layers)
    assert len(own) == count and set(own) == {n for n, p in whole.named_parameters() if p.requires_grad and not n.startswith('head')}
    assert all(p.dtype == torch.float32 for p in own.values())
    assert all(p.dtype == torch.bfloat16 for n, p in whole.named_parameters() if n not in own and not n.startswith('head'))
    after = run(x)
    assert after.dtype == torch.bfloat16 and torch.allclose(after.float(), before.float(), atol=.05)
    after.float().square().sum().backward()
    assert all(p.grad is not None and p.grad.abs().max() > 0 for p in own.values())
    with pytest.raises(ValueError):
        open_image_parts(whole.model, layers)


def test_small_steps_count_and_a_saved_run_goes_on_with_the_same_steps():
    x, runs = torch.randn(3, 4), []
    for interrupted in (False, True):
        whole, run = policy()
        open_image_parts(whole.model, 1)
        training = ImageTraining(whole, 1, 1e-6, warmup=3)
        first = {n: p.detach().clone() for n, p in training.own.items()}
        for step in range(4):
            if interrupted and step == 2:
                saved = training.state()
                saved = dict(saved, model={n: v.clone() for n, v in saved['model'].items()})
                whole, run = policy()
                open_image_parts(whole.model, 1)
                training = ImageTraining(whole, 1, 1e-6, saved, 3)
            training.zero_grad()
            run(x).float().square().sum().backward()
            assert all(size > 0 for size in training.step(share=.5).values())
        assert all(not torch.equal(p, first[n]) for n, p in training.own.items())  # In half precision steps this small would be lost.
        runs.append({n: p.detach().clone() for n, p in training.own.items()})
    assert all(torch.equal(runs[0][n], runs[1][n]) for n in runs[0])


def test_the_first_open_layer_gets_an_input_with_a_gradient():
    """Without one the Mac's GPU returns unset memory as the gradient of the first normalization."""
    whole, run = policy()
    open_image_parts(whole.model, 2)
    layers, seen = whole.model.vlm_with_expert.vlm.vision_model.encoder.layers, []
    layers[1].linear.register_forward_pre_hook(lambda module, args: seen.append(args[0].requires_grad))
    run(torch.randn(3, 4))
    with torch.no_grad():
        run(torch.randn(3, 4))
    assert seen == [True, False]


def test_there_are_only_so_many_layers():
    with pytest.raises(ValueError, match='3 layers'):
        image_parts(policy()[0].model, 4)
