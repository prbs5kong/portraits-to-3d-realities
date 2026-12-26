"""EG3D as a frozen generator that is driven by W_tri codes.

W_tri = (w_shared, w_xy, w_xz, w_yz, w_sp), 27 codes of 512 numbers:

    w_shared  12  style blocks 4 to 128 of the StyleGAN2 backbone
    w_plane  3x3  the last style block, run once for each of the three planes; each run keeps only its own plane
    w_sp       6  the super-resolution module

"yz" is the paper's name for the third plane. The released EG3D samples it at (z, x).
"""
import math
import pickle
import sys

import torch
from torch import nn

from .assets import eg3d_source, fetch

N_SHARED, N_PLANE, N_SP = 12, 3, 6
N_CODES = {'wplus': 14, 'wtri': N_SHARED + 3 * N_PLANE + N_SP}
INTRINSICS = [4.2647, 0, .5, 0, 4.2647, .5, 0, 0, 1]


def load_eg3d():
    """Unpickle NVIDIA's released FFHQ generator, without its compiled CUDA ops."""
    if not torch.cuda.is_available():
        raise SystemExit('EG3D needs an NVIDIA GPU, and PyTorch does not see one.')
    if str(eg3d_source()) not in sys.path:
        sys.path.insert(1, str(eg3d_source()))    # behind this repository, because EG3D has a train.py too
    from torch_utils.ops import bias_act, upfirdn2d
    bias_act._init = upfirdn2d._init = lambda: False    # use the plain PyTorch versions
    with open(fetch('eg3d'), 'rb') as f:
        return pickle.load(f)['G_ema'].eval().requires_grad_(False)


def style_block(block, x, img, w, noise='const'):
    """One StyleGAN2 block with one code per layer: features x, and the running sum of the outputs img."""
    if x is None:
        x = block.const.repeat(len(w), 1, 1, 1)
    else:
        x = block.conv0(x, w[:, 0], noise_mode=noise, fused_modconv=False)
    x = block.conv1(x, w[:, -2], noise_mode=noise, fused_modconv=False)
    out = block.torgb(x, w[:, -1], fused_modconv=False).float()
    if img is not None:
        from torch_utils.ops.upfirdn2d import upsample2d
        out = out + upsample2d(img, block.resample_filter)
    return x, out


def orbit(yaw, pitch, radius=2.7, target=(0, 0, .2)):
    """Camera labels (N, 25) that look at the head from the given angles in radians (0, 0 is frontal)."""
    yaw, pitch = torch.as_tensor(yaw).float().view(-1), torch.as_tensor(pitch).float().view(-1)
    yaw, pitch = torch.broadcast_tensors(yaw, pitch)
    target = torch.tensor(target, device=yaw.device).float()
    eye = radius * torch.stack([pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos()], 1)
    z = nn.functional.normalize(target - eye, dim=1)                       # viewing direction
    x = nn.functional.normalize(torch.cross(z, torch.tensor([[0., 1, 0]], device=yaw.device).expand_as(z), dim=1), dim=1)
    y = torch.cross(z, x, dim=1)
    pose = torch.eye(4, device=yaw.device).repeat(len(yaw), 1, 1)
    pose[:, :3] = torch.stack([x, y, z, eye], 2)
    return torch.cat([pose.flatten(1), torch.tensor(INTRINSICS, device=yaw.device).expand(len(yaw), 9)], 1)


def swing(cam, frames, side=.5, up=.12):
    """Camera labels (frames, 25) for a turning head: start at the camera `cam` (25,), look from both sides, come back."""
    x, y, z = nn.functional.normalize(cam[[3, 7, 11]], dim=0)
    yaw, pitch = torch.atan2(x, z), torch.asin(y)
    t = torch.arange(frames) * 2 * math.pi / frames
    t = t - .6 * t.sin()                                                   # slow at the start and at the end
    back = (1 + t.cos()) / 2                                               # from 1 at `cam` to 0 halfway, where the view is frontal
    path = orbit(yaw * back + side * t.sin(), pitch * back + up * (2 * t).sin())
    pose = path[:, :16].view(-1, 4, 4)
    pose = pose @ torch.linalg.inv(pose[:1]) @ cam[:16].view(4, 4)         # now the first camera is exactly `cam`
    return torch.cat([pose.flatten(1), path[:, 16:]], 1)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.eg3d = load_eg3d()
        self.register_buffer('w_avg', self.eg3d.backbone.mapping.w_avg.clone(), persistent=False)

    @staticmethod
    def to_wtri(w):
        """Write a W+ code (14 vectors) in the W_tri layout. Both give the same image."""
        if w.shape[1] == N_CODES['wtri']:
            return w
        last, sp = w[:, N_SHARED - 1:], w[:, -1:]
        return torch.cat([w[:, :N_SHARED], last, last, last, sp.expand(-1, N_SP, -1)], 1)

    def planes(self, w):
        """Codes -> tri-plane features (N, 3, 32, 256, 256)."""
        w, net = self.to_wtri(w), self.eg3d.backbone.synthesis
        *blocks, last = [getattr(net, f'b{res}') for res in net.block_resolutions]
        x = img = None
        i = 0
        for block in blocks:
            x, img = style_block(block, x, img, w[:, i:i + block.num_conv + 1])
            i += block.num_conv
        # The last block runs three times, with w_xy, w_xz and w_yz. Run k keeps the channels of plane k.
        w_plane = w[:, N_SHARED:-N_SP].reshape(-1, N_PLANE, w.shape[-1])
        img = style_block(last, x.repeat_interleave(3, 0), img.repeat_interleave(3, 0), w_plane)[1]
        img = img.view(-1, 3, 3, 32, *img.shape[-2:])
        return torch.stack([img[:, k, k] for k in range(3)], 1)

    def render(self, planes, w, cam, rays=128, samples=48):
        """Volume-render the tri-planes from `cam` with rays x rays pixels, then upsample.

        Returns the 512 px image and the raw rendering.
        """
        net, n = self.eg3d, len(cam)
        options = dict(net.rendering_kwargs, depth_resolution=samples, depth_resolution_importance=samples)
        with torch.autocast('cuda', enabled=False):   # rays need full precision, or the picture gets fine lines
            origins, directions = net.ray_sampler(cam[:, :16].view(n, 4, 4), cam[:, 16:].view(n, 3, 3), rays)
            feat = net.renderer(planes.float(), net.decoder, origins, directions, options)[0]
        feat = feat.transpose(1, 2).reshape(n, -1, rays, rays)
        w_sp, raw, sr = self.to_wtri(w)[:, -N_SP:], feat[:, :3], net.superresolution
        if rays != 128:
            feat = nn.functional.interpolate(feat, (128, 128), mode='bilinear', antialias=True)
        x, img = style_block(sr.block0, feat, feat[:, :3], w_sp[:, :3], noise='none')
        _, img = style_block(sr.block1, x, img, w_sp[:, 3:], noise='none')
        return img, raw

    def forward(self, w, cam, **options):
        return self.render(self.planes(w), w, cam, **options)
