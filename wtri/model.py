"""Two ways to find the W_tri codes of a portrait. Both use the same generator.

Encoder    the method of the paper: predict the codes, render them, correct them, and so on (ReStyle)
Denoiser   an extra that is not in the paper: a diffusion model that turns noise into the codes while looking at the photo
"""
import torch
import torch.nn.functional as F
from torch import nn

from .assets import fetch
from .generator import N_CODES, N_SP, Generator
from .irse import Trunk

SIZE = 256   # input size of the encoders


class StyleHeads(nn.Module):
    """`n` small convolutional heads, one per style code: (N, 512, size, size) -> (N, n, 512)."""

    def __init__(self, n, size, dim=512):
        super().__init__()
        self.n, layers = n, []
        while size > 1:   # grouped convolutions keep the heads independent of each other
            layers += [nn.Conv2d(dim * n if layers else dim, dim * n, 3, 2, 1, groups=n if layers else 1), nn.LeakyReLU()]
            size //= 2
        self.heads = nn.Sequential(*layers, nn.Conv2d(dim * n, dim * n, 1, groups=n))

    def forward(self, x):
        return self.heads(x).view(len(x), self.n, -1)


class BackboneEncoder(nn.Module):
    """Codes of the StyleGAN2 backbone, from the last 16 x 16 feature map."""

    def __init__(self, n):
        super().__init__()
        self.trunk = Trunk(in_channels=6)
        self.heads = StyleHeads(n, 16)

    def forward(self, x):
        return self.heads(self.trunk(x)[-1])


class SuperresEncoder(nn.Module):
    """Codes of the super-resolution module, from a 64 x 64 feature pyramid level (pSp)."""

    def __init__(self, n):
        super().__init__()
        self.trunk = Trunk(in_channels=6)
        self.lateral = nn.ModuleList([nn.Conv2d(128, 512, 1), nn.Conv2d(256, 512, 1)])
        self.heads = StyleHeads(n, 64)

    def forward(self, x):
        fine, middle, coarse = self.trunk(x)
        up = lambda a, b: F.interpolate(a, b.shape[-2:], mode='bilinear') + b
        return self.heads(up(up(coarse, self.lateral[1](middle)), self.lateral[0](fine)))


class Encoder(nn.Module):
    """Portrait and current rendering (both 256 px) -> update of the codes."""

    def __init__(self, space='wtri'):
        super().__init__()
        self.space = space
        tri = space == 'wtri'
        self.backbone = BackboneEncoder(N_CODES[space] - N_SP * tri)
        self.superres = SuperresEncoder(N_SP) if tri else None

    def forward(self, image, rendering):
        x = torch.cat([image, rendering], 1)
        w = self.backbone(x)
        return torch.cat([w, self.superres(x)], 1) if self.superres else w


class Denoiser(nn.Module):
    """Diffusion model over the 27 codes: a transformer that attends to the photo."""

    def __init__(self, dim=512, depth=8, heads=8):
        super().__init__()
        n = N_CODES['wtri']
        self.trunk = Trunk(in_channels=3)
        self.photo_position = nn.Parameter(torch.randn(256, dim) * .02)
        self.code_position = nn.Parameter(torch.randn(n, dim) * .02)
        self.time = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        layer = nn.TransformerDecoderLayer(dim, heads, 4 * dim, dropout=0, activation='gelu', batch_first=True, norm_first=True)
        self.blocks = nn.TransformerDecoder(layer, depth, nn.LayerNorm(dim))
        self.first, self.last = nn.Linear(512, dim), nn.Linear(dim, 512)
        self.register_buffer('mean', torch.zeros(n, 512))   # of the codes, set by train_diffusion.py
        self.register_buffer('std', torch.ones(n, 512))

    def look(self, photo):
        """Photo (N, 3, 256, 256) -> 256 tokens, one per 16 x 16 pixels."""
        return self.trunk(photo)[-1].flatten(2).transpose(1, 2) + self.photo_position

    def forward(self, x, t, photo_tokens):
        """Noisy codes x at time t (0 is pure noise, 1 is clean) -> clean codes."""
        x = self.first(x) + self.code_position + self.time(t.view(-1, 1, 1))
        return self.last(self.blocks(x, photo_tokens))


def mixed_precision():
    """bfloat16 where the GPU has it. Older ones (before 2020, such as the T4) only emulate it, so they use full precision."""
    return torch.autocast('cuda', torch.bfloat16, enabled=torch.cuda.get_device_capability()[0] >= 8)


def resize(x, size=SIZE):
    return F.interpolate(x, (size, size), mode='bilinear', antialias=True, align_corners=False)


class Inverter(nn.Module):
    """The full model: the encoder or the diffusion model, in front of the frozen generator."""

    def __init__(self, space='wtri', method='encoder'):
        super().__init__()
        self.space = space
        self.encoder = Encoder(space) if method == 'encoder' else None
        self.denoiser = Denoiser() if method == 'diffusion' else None
        self.generator = Generator()
        self.average_planes = None

    def average(self, cam):
        """Starting point of the refinement: the average face, seen from the portrait's camera."""
        w = self.generator.w_avg.expand(len(cam), N_CODES[self.space], -1)
        with torch.no_grad():
            if self.average_planes is None:
                self.average_planes = self.generator.planes(w[:1])
            return w, resize(self.generator.render(self.average_planes.repeat(len(cam), 1, 1, 1, 1), w, cam)[0])

    def refine(self, image, w, rendering):
        """One pass. `image` and `rendering` are 256 px views of the same camera."""
        with mixed_precision():
            return w + self.encoder(image, rendering).float()

    @torch.no_grad()
    def forward(self, image, cam, passes=5):
        """Portrait (N, 3, 512, 512) in [-1, 1] and its camera (N, 25) -> codes."""
        if self.denoiser is not None:
            return self.diffuse(image)
        image = resize(image)
        w, rendering = self.average(cam)
        for i in range(passes):
            w = self.refine(image, w, rendering)
            if i < passes - 1:
                rendering = resize(self.generator(w, cam)[0])
        return w

    @torch.no_grad()
    def diffuse(self, image, steps=20):
        """The same with diffusion: start from random codes and remove the noise in small steps. Needs no camera."""
        x = torch.randn(len(image), N_CODES['wtri'], 512, device=image.device)
        with mixed_precision():
            photo_tokens = self.denoiser.look(resize(image))
            for i in range(steps):
                clean = self.denoiser(x, x.new_full((len(x),), i / steps), photo_tokens).float()
                x = x + (clean - x) / (steps - i)
        return x * self.denoiser.std + self.denoiser.mean


def load_model(method='encoder', path=None):
    """The model with trained weights: the released ones, or your own from `path`. The method is encoder or diffusion."""
    state = torch.load(path or fetch(method), map_location='cpu', weights_only=True)
    model = Inverter(state['space'], method)
    part = 'encoder' if method == 'encoder' else 'denoiser'
    getattr(model, part).load_state_dict(state[part])
    return model.cuda().eval().requires_grad_(False)
