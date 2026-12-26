"""Which pixels of the wrist picture show the told piece: predicted in training only, to teach the parts the action comes from.

One learned question is put to the action part's features, whose answer has to carry which piece is meant and where. It then
marks that piece on the image encoder's own patches, 24 x 32 of them, refined to 96 x 128. It is never told the box: whatever it knows
about the piece's identity, the action part must hold. Nothing of this runs when actions are sampled, and the
model's checkpoint does not contain it: its weights lie beside it in ``mask_head.pt``, so older code reads the checkpoint as before.
"""
import torch
from torch import nn
import torch.nn.functional as F

FILE = 'mask_head.pt'
PATCHES = 32  # A side of the encoder's square of patches; the wrist picture fills the lower 24 rows, above it is black.
ROWS = 24
SIZE = 4 * ROWS, 4 * PATCHES
RAMP = 100  # Steps over which its gradient into the rest of the model grows to its share.
FINGERS, AWAY = (160, 130), 40  # Where the gap between the fingers appears in the 320 x 240 picture, x and y (the point whose nearest piece is most often the told one), and how far is far.
SMOOTH = 64  # Pixels of the prediction, about the size of a distant piece. Added to a piece's area, so that an empty mask has a finite loss.


def scaled(value, share):
    """The same numbers; only ``share`` of the gradient goes on into where they come from."""
    return value if share == 1 else value.detach() + share * (value - value.detach()) if share else value.detach()


class MaskHead(nn.Module):
    def __init__(self, patch, token, action, width=128, heads=4):
        super().__init__()
        self.question = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.of_action = nn.Sequential(nn.LayerNorm(action), nn.Linear(action, width))
        self.ask = nn.MultiheadAttention(width, heads, batch_first=True)
        self.answer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.of_patch = nn.Sequential(nn.LayerNorm(patch), nn.Linear(patch, width))
        self.of_token = nn.Sequential(nn.LayerNorm(token), nn.Linear(token, width))
        self.place = nn.Parameter(torch.zeros(1, width, ROWS, PATCHES))
        self.change = nn.Linear(width, 2 * width)  # What is asked for changes the picture's features before they are refined.
        self.refine = nn.Sequential(
            nn.GroupNorm(8, width), nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(width, width // 2, 3, padding=1), nn.GroupNorm(8, width // 2), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(width // 2, width // 4, 3, padding=1), nn.SiLU(),
        )
        self.mark = nn.Linear(width, width // 4)
        self.level = nn.Parameter(torch.tensor(-4.))  # At first nearly every pixel is "not the piece", as in the pictures.

    def forward(self, patches, tokens, action):
        """``[batch, 96, 128]`` logits from the encoder's patches, the connector's tokens and the action part's features."""
        batch = len(patches)
        known = self.of_action(action.float())
        told = self.question.expand(batch, -1, -1)
        told = self.answer(told + self.ask(told, known, known, need_weights=False)[0])[:, 0]
        side = round(tokens.shape[1] ** .5)
        if patches.shape[1] != PATCHES ** 2 or side ** 2 != tokens.shape[1] or PATCHES % side:
            raise ValueError(f'unexpected picture features: {tuple(patches.shape)}, {tuple(tokens.shape)}')
        fine = self.of_patch(patches.float()).transpose(1, 2).unflatten(2, (PATCHES, PATCHES))
        coarse = self.of_token(tokens.float()).transpose(1, 2).unflatten(2, (side, side))
        coarse = coarse.repeat_interleave(PATCHES // side, 2).repeat_interleave(PATCHES // side, 3)
        seen = (fine + coarse)[:, :, PATCHES - ROWS:] + self.place
        scale, shift = self.change(told)[:, :, None, None].chunk(2, 1)
        seen = self.refine(seen * (1 + scale) + shift)
        return torch.einsum('bchw,bc->bhw', seen, self.mark(told)) / seen.shape[1] ** .5 + self.level


def attach_mask_head(policy, weights=None):
    """Give the model the head, new or with saved ``weights``. ``mask_to_base`` is the share of its gradient that reaches the action part and the open image parts."""
    model = policy.model
    if hasattr(model, 'mask_head'):
        raise ValueError('the model has a mask head already')
    expert = model.vlm_with_expert
    vlm = expert.get_vlm_model()
    head = MaskHead(vlm.vision_model.config.hidden_size, vlm.text_model.config.hidden_size, expert.expert_hidden_size)
    if weights is not None:
        head.load_state_dict(weights)
    model.mask_head = head.to(next(model.action_out_proj.parameters()).device)
    model.mask_to_base, model.picture_features = 1., None

    def keep(module, args, output):
        model.picture_features = args[0], output
    vlm.connector.register_forward_hook(keep)
    return model.mask_head


def predicted_mask(model, action):
    """The head's logits for the picture that has just gone through the model."""
    (patches, tokens), model.picture_features = model.picture_features, None
    share, seen = model.mask_to_base, getattr(model, 'mask_to_images', None)
    seen = share if seen is None else seen
    return model.mask_head(scaled(patches, seen), scaled(tokens, seen), scaled(action, share))


def picture_weights(masks, far=1.):
    """How much each picture's mask counts: ``far`` where the piece is in view but nowhere near the fingers, else 1. There "mark what is at the fingers" is wrong, and only knowing which piece is meant helps."""
    rows, columns = torch.meshgrid(torch.arange(masks.shape[1], device=masks.device), torch.arange(masks.shape[2], device=masks.device), indexing='ij')
    near = (columns - FINGERS[0]) ** 2 + (rows - FINGERS[1]) ** 2 <= AWAY ** 2
    return torch.where(masks.flatten(1).any(1) & ~(masks & near).flatten(1).any(1), float(far), 1.)


def share_now(step, target, ramp=None, file=None):
    """The mask's share of the gradient at ``step``: from what an earlier run had, ``ramp`` (its last step and share), evenly to ``target``; then what ``file`` says, if somebody lowered it while the run goes on."""
    if file is not None and file.exists():
        target = min(target, float(file.read_text()))  # Only ever less than was agreed.
    if ramp is None:
        return target
    return ramp['before'] + (target - ramp['before']) * min(1., (step - ramp['step']) / RAMP)


def mask_target(masks):
    """``[batch, 240, 320]`` of yes and no as the share of each predicted pixel that the piece covers."""
    return F.interpolate(masks[:, None].float(), size=(480, 640), mode='nearest').unfold(2, 5, 5).unfold(3, 5, 5).mean((-1, -2))[:, 0]


def mask_losses(logits, target):
    """One loss per picture: how wrong the pixels are, the clear ones counting little, and how badly the two areas overlap. Finite and small for a right empty mask."""
    chance = logits.sigmoid()
    wrong = F.binary_cross_entropy_with_logits(logits, target, reduction='none') * (chance - target).square()
    area = target.sum((1, 2))
    overlap = 1 - (2 * (chance * target).sum((1, 2)) + 1) / (chance.sum((1, 2)) + area + 1)
    return wrong.sum((1, 2)) / (area + SMOOTH) + overlap


class MaskTraining:
    """The head's own optimizer: it starts at step 0, and the old one's saved entries stay as they are."""

    def __init__(self, policy, rate, saved=None, warmup=RAMP):
        self.head = getattr(policy.model, 'mask_head', None) or attach_mask_head(policy)
        self.own = {f'model.mask_head.{name}': p for name, p in self.head.named_parameters()}
        self.rate, self.warmup, self.taken = rate, warmup, 0
        self.optimizer = torch.optim.AdamW(list(self.own.values()), lr=rate, weight_decay=0.)
        if saved is not None:
            self.head.load_state_dict(saved['model'])
            self.optimizer.load_state_dict(saved['optimizer'])
            self.taken = saved['taken']

    def share(self):
        """How much of its full share the head's gradient into the model has reached for the next step."""
        return min(1., (self.taken + 1) / RAMP)

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    def step(self, share=1.):
        size = float(torch.nn.utils.clip_grad_norm_(list(self.own.values()), 10))
        if not size < float('inf'):
            raise FloatingPointError('Non-finite gradients of the mask head; previous checkpoint preserved')
        self.taken += 1
        for group in self.optimizer.param_groups:
            group['lr'] = self.rate * share * min(1., self.taken / max(1, self.warmup))
        self.optimizer.step()
        return size

    def state(self):
        return dict(model={name: p.detach().cpu() for name, p in self.head.state_dict().items()}, optimizer=self.optimizer.state_dict(), taken=self.taken)
