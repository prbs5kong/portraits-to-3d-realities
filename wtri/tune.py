"""Optional last step: fit the generator to one portrait while its codes stay fixed (pivotal tuning, as in PTI)."""
import copy

import torch
import torch.nn.functional as F

from .model import resize
from .losses import perceptual_loss


def tune(generator, w, image, mask, cam, steps=200, lr=2e-3):
    """Returns a copy of the generator that reproduces `image` more closely."""
    generator = copy.deepcopy(generator)
    net = generator.eg3d
    params = [p for part in (net.backbone.synthesis, net.superresolution, net.decoder) for p in part.parameters()]
    opt = torch.optim.Adam([p.requires_grad_(True) for p in params], lr)
    perceptual = perceptual_loss().to(w.device)
    small, raw_target, raw_mask = resize(image), resize(image, 128), resize(mask, 128)
    for i in range(steps):
        opt.param_groups[0]['lr'] = lr * min(1, 2 - 2 * i / steps)
        with torch.autocast('cuda', torch.bfloat16):
            out, raw = generator(w, cam)
        out = torch.where(mask > 0, out, image)
        loss = F.mse_loss(out, image) + ((raw - raw_target).square() * raw_mask).mean() + perceptual(resize(out), small).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return generator.requires_grad_(False)
