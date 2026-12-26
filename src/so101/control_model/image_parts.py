"""Training of the image connector and the last layers of the image encoder, which are frozen by default.

The base model keeps them in half precision, where a small step rounds to none. So the trained ones are held in full
precision, and what goes in and out is converted at their borders; the frozen parts stay as they are. The model's own
settings say how much is open (``EntityModelConfig.image_layers``), so a checkpoint is read back in full precision too, and
code that does not know about it refuses the checkpoint instead of rounding it.
"""
import torch


def image_parts(model, layers):
    """``{name: parameter}`` of the connector, and with ``layers`` of that many last encoder layers and the norm after them. Names are those in the policy."""
    vlm = model.vlm_with_expert.get_vlm_model()
    chosen = [vlm.connector]
    if layers:
        encoder = vlm.vision_model.encoder.layers
        if not 0 < layers <= len(encoder):
            raise ValueError(f'the image encoder has {len(encoder)} layers')
        chosen += [*encoder[-layers:], vlm.vision_model.post_layernorm]
    wanted = {id(p) for part in chosen for p in part.parameters()}
    return {f'model.{name}': p for name, p in model.named_parameters() if id(p) in wanted}


def _converted(value, dtype):
    if isinstance(value, torch.Tensor):
        return value.to(dtype) if value.is_floating_point() and value.dtype != dtype else value
    if isinstance(value, tuple):
        return tuple(_converted(item, dtype) for item in value)
    return value


def open_image_parts(model, layers):
    """Hold these parts in full precision and let them be trained. Once per model."""
    if getattr(model, 'open_image_layers', None) is not None:
        raise ValueError('the image parts are open already')
    vlm = model.vlm_with_expert.get_vlm_model()
    frozen = next(vlm.text_model.parameters()).dtype
    own = image_parts(model, layers)
    for p in own.values():
        p.data = p.data.float()
        p.requires_grad_(True)
    first = vlm.vision_model.encoder.layers[-layers] if layers else vlm.connector
    first.register_forward_pre_hook(lambda module, args, kwargs: (_converted(args, torch.float32), {k: _converted(v, torch.float32) for k, v in kwargs.items()}), with_kwargs=True)
    vlm.connector.register_forward_hook(lambda module, args, output: output.to(frozen))  # The frozen language model goes on in its own precision.
    model.open_image_layers = layers
    return own


class ImageTraining:
    """An optimizer of their own for the image parts, with their own low rate. It starts at step 0: taken into the old one, their first steps would be several times too large."""

    def __init__(self, policy, layers, rate, saved=None):
        self.own, self.rate = image_parts(policy.model, layers), rate
        if saved is not None:
            if saved['model'].keys() != self.own.keys():
                raise ValueError('the saved image parts are others')
            with torch.no_grad():
                for name, value in saved['model'].items():
                    self.own[name].copy_(value.to(self.own[name].device))
        self.optimizer = torch.optim.AdamW(list(self.own.values()), lr=rate, weight_decay=0.)
        if saved is not None:
            self.optimizer.load_state_dict(saved['optimizer'])

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    def step(self, share=1.):
        """One step at ``share`` of the rate. Returns the size of the gradient, which is limited apart from that of the other parts."""
        size = float(torch.nn.utils.clip_grad_norm_(list(self.own.values()), 10))
        if not size < float('inf'):
            raise FloatingPointError('Non-finite gradients of the image parts; previous checkpoint preserved')
        for group in self.optimizer.param_groups:
            group['lr'] = self.rate * share
        self.optimizer.step()
        return size

    def state(self):
        return dict(model={name: p.detach().cpu() for name, p in self.own.items()}, optimizer=self.optimizer.state_dict())
