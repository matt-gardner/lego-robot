"""Same-call batching must preserve order/masks and never retain old features."""
import pytest
import torch

from so101.control_model.vision_batching import batched_history_prefix


class Vision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.))
        self.calls = []
    def embed_image(self, image):
        self.calls.append(tuple(image.shape))
        return image.flatten(1).sum(1)[:, None, None]*self.scale


def images(offset=0.):
    result = []
    for i in range(4):
        image = torch.full((2, 3, 2, 2), offset+i)
        image[1] += 10
        result.append(image)
    return result


def test_exact_order_masks_and_batch_rows_with_one_encoder_call():
    vm = Vision().eval(); source = images(); masks = [torch.tensor([True, False])]*4
    def prefix(imgs, image_masks):
        assert image_masks is masks
        return torch.cat([vm.embed_image(image) for image in imgs], dim=1)
    original = vm.embed_image
    with torch.no_grad():
        reference = prefix(source, masks); vm.calls.clear(); stats = {}
        candidate = batched_history_prefix(prefix, vm, source, masks, statistics=stats)
    torch.testing.assert_close(reference, candidate, rtol=0, atol=0)
    assert vm.calls == [(8, 3, 2, 2)]
    assert vm.embed_image == original
    assert stats["history_images"] == 4 and stats["encoded_rows"] == 8
    assert vm.scale.requires_grad
    vm.train()
    vm.embed_image(source[0]).sum().backward()
    assert vm.scale.grad is not None and torch.isfinite(vm.scale.grad)


def test_second_call_uses_changed_images_and_weights_not_stale_features():
    vm = Vision().eval()
    def prefix(imgs): return torch.cat([vm.embed_image(image) for image in imgs], 1)
    with torch.no_grad():
        first = batched_history_prefix(prefix, vm, images())
        vm.scale.add_(3)
        changed = images(20.)
        second = batched_history_prefix(prefix, vm, changed)
        expected = prefix(changed)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    assert not torch.equal(first, second)


def test_exception_restores_original_callable_and_wrong_order_is_rejected():
    vm = Vision().eval(); source = images(); original = vm.embed_image
    with torch.no_grad(), pytest.raises(RuntimeError, match="assembly"):
        batched_history_prefix(lambda imgs: (_ for _ in ()).throw(RuntimeError("assembly")), vm, source)
    assert vm.embed_image == original
    def reverse(imgs): return torch.cat([vm.embed_image(image) for image in reversed(imgs)], 1)
    with torch.no_grad(), pytest.raises(ValueError, match="order/identity"):
        batched_history_prefix(reverse, vm, source)
    assert vm.embed_image == original


def test_training_grad_or_mismatched_images_are_not_silently_adapted():
    vm = Vision().eval(); source = images()
    with pytest.raises(ValueError, match="actor-only"):
        batched_history_prefix(lambda imgs: None, vm, source)
    vm.train()
    with torch.no_grad(), pytest.raises(ValueError, match="actor-only"):
        batched_history_prefix(lambda imgs: None, vm, source)
    vm.eval(); source[-1] = torch.zeros(1, 3, 3, 3)
    with torch.no_grad(), pytest.raises(ValueError, match="matching shapes"):
        batched_history_prefix(lambda imgs: None, vm, source)
