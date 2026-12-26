"""Reconstruction loss (Eq. 1 of the paper). The cycle loss L_cyc (Eq. 3) lives in train.py."""
import warnings
from pathlib import Path

import lpips
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet50

from .assets import load
from .model import resize
from .irse import FaceID


def perceptual_loss(**options):
    """LPIPS with AlexNet."""
    with warnings.catch_warnings():     # it calls torchvision in a deprecated way
        warnings.simplefilter('ignore')
        net = lpips.LPIPS(net='alex', pretrained=False, verbose=False, **options)
    weights = Path(lpips.__file__).parent / 'weights' / 'v0.1' / 'alex.pth'     # in the old file format, see load() in assets.py
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=False), strict=False)
    return net.eval().requires_grad_(False)


def face_area(x):
    """112 px ArcFace crop. The generator's framing is fixed, so one box fits every portrait."""
    n = x.shape[-1] / 512
    return resize(x[..., :round(420 * n), round(46 * n):round(466 * n)], 112)


class ReconstructionLoss(nn.Module):
    WEIGHTS = dict(l2=1., lpips=.8, id=.5, sim=.2, reg=.005)

    def __init__(self):
        super().__init__()
        self.lpips = perceptual_loss()
        self.arcface = FaceID()
        self.arcface.load_state_dict(load('ir_se50'))
        moco = resnet50()
        state = load('moco')['state_dict']
        prefix = 'module.encoder_q.'
        moco.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix) and '.fc.' not in k}, strict=False)
        moco.fc = nn.Identity()
        self.moco = moco
        self.eval().requires_grad_(False)

    def forward(self, w, w_avg, image, raw, target, mask):
        """`image` and `raw` are renderings, `target` is the 512 px portrait and `mask` its valid pixels."""
        image = torch.where(mask > 0, image, target)      # pixels outside the photo do not count
        small, small_target = resize(image), resize(target)
        raw_target, raw_mask = resize(target, raw.shape[-1]), (resize(mask, raw.shape[-1]) > .99).float()
        similarity = lambda net, a, b: F.cosine_similarity(net(a), net(b).detach()).mean()
        with torch.autocast('cuda', torch.bfloat16):
            terms = dict(
                l2=F.mse_loss(image, target) + ((raw - raw_target).square() * raw_mask).mean(),
                lpips=self.lpips(small, small_target).mean(),
                id=1 - similarity(self.arcface, face_area(image), face_area(target)),
                sim=1 - similarity(self.moco, resize(small, 224), resize(small_target, 224)),
                reg=(w - w_avg).norm(dim=2).mean())
        return sum(self.WEIGHTS[k] * v.float() for k, v in terms.items()), {k: v.item() for k, v in terms.items()}
