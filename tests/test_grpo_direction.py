"""The record of an update's direction: the tries' own gradient comes back out of the optimizer's running mean."""
import torch

from so101 import grpo_direction
from so101.grpo_direction import alike, looked_at, remember, went


def test_the_gradient_of_one_update_comes_without_the_momentum_of_the_last(monkeypatch, tmp_path):
    monkeypatch.setattr(grpo_direction, 'EVERY', 1)
    torch.manual_seed(0)
    parameters = [torch.nn.Parameter(torch.randn(40, 50)), torch.nn.Parameter(torch.randn(7)), torch.nn.Parameter(torch.randn(900))]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.)
    def update(gradients):
        before = looked_at(parameters, optimizer.state_dict())
        for parts in gradients:
            for i, g in parts.items():
                parameters[i].grad = g
            optimizer.step()
        return went(before, looked_at(parameters, optimizer.state_dict()))
    some = lambda: {0: torch.randn(40, 50), 2: torch.randn(900)}  # The second never gets a gradient, as some of the model's don't.
    first, second = [some() for _ in range(4)], [some() for _ in range(4)]
    a, b = update(first), update(second)
    own = torch.cat([sum(.9 ** (3 - k) * .1 * g[0] for k, g in enumerate(second)).flatten(), torch.zeros(7), sum(.9 ** (3 - k) * .1 * g[2] for k, g in enumerate(second))])
    assert b['steps'] == 4 and float(b['gradient'] @ own / own.norm()) > .9999
    assert alike(a, b)['way'] > .2 and abs(alike(a, b)['gradient']) < .08  # Only the momentum makes them look alike.
    assert remember(tmp_path, 1, a)['like_the_last'] is None
    told = remember(tmp_path, 2, b, starts=20)['like_the_last']
    assert all(abs(told[name] - value) < .002 for name, value in alike(a, b).items())
    assert torch.load(tmp_path / '2.pt', weights_only=True)['starts'] == 20


def test_nothing_applied_has_no_direction():
    p = [torch.nn.Parameter(torch.zeros(40))]
    state = torch.optim.AdamW(p).state_dict()
    assert went(looked_at(p, state), looked_at(p, state)) is None
