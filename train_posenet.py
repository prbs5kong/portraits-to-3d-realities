"""Train the network that corrects face crops and estimates cameras (PoseNet in wtri/faces.py). Takes half an hour.

    python train_posenet.py data/ffhq weights/posenet.pt

It learns from FFHQ with EG3D's official cameras, and from EG3D samples, whose cameras are exact.
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from wtri.data import split
from wtri.model import resize
from wtri.faces import PoseNet
from wtri.generator import Generator

SIZE = 384      # of the training crops


def jitter(x, cam):
    """Shift, zoom and turn the crops at random.

    Returns the crops, their cameras, and the correction that undoes shift and zoom.
    """
    n = len(x)
    fix = (torch.rand(n, 3, device=x.device) * 2 - 1) * x.new_tensor([.06, .06, .16])
    roll = torch.rand(n, device=x.device) * .16 - .08
    turn = torch.eye(3, device=x.device).repeat(n, 1, 1)
    turn[:, 0, 0] = turn[:, 1, 1] = roll.cos()
    turn[:, 1, 0], turn[:, 0, 1] = roll.sin(), -roll.sin()
    warp = turn[:, :2] * (-fix[:, 2]).exp()[:, None, None]          # new pixel -> old pixel
    warp[:, :, 2] = -2 * (warp[:, :, :2] @ fix[:, :2, None])[:, :, 0]
    x = F.grid_sample(x, F.affine_grid(warp, x.shape, align_corners=False), padding_mode='reflection', align_corners=False)
    pose = cam[:, :16].view(n, 4, 4).clone()
    pose[:, :3, :3] = pose[:, :3, :3] @ turn
    return x, torch.cat([pose.flatten(1), cam[:, 16:]], 1), fix


def augment(x):
    """Change contrast, brightness and sharpness at random."""
    rand = lambda lo, hi: torch.rand(len(x), 1, 1, 1, device=x.device) * (hi - lo) + lo
    x = x * rand(.6, 1.3) + rand(-.3, .3)
    blurred = F.interpolate(F.avg_pool2d(x, 4), scale_factor=4, mode='bilinear')
    return torch.lerp(x, blurred, rand(-.3, 1).clamp(min=0)).clamp(-1, 1)


def errors(cam, target):
    """Angle in degrees between the viewing directions, and between the full rotations."""
    view = F.cosine_similarity(cam[:, [3, 7, 11]], target[:, [3, 7, 11]]).clamp(-1, 1).acos()
    a, b = (c[:, :16].view(-1, 4, 4)[:, :3, :3] for c in (cam, target))
    turn = (((a * b).sum((1, 2)) - 1) / 2).clamp(-1, 1).acos()
    return view.rad2deg(), turn.rad2deg()


def main(args):
    args.out.parent.mkdir(parents=True, exist_ok=True)
    train, test = split(args.data)
    loader = DataLoader(train, args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    generator = Generator().cuda()
    cams = torch.tensor([c for _, c in train.items]).cuda()
    fakes, fake_cams = [], cams[torch.randint(len(cams), (args.fakes,))]
    with torch.no_grad():
        for c in fake_cams.split(16):
            w = generator.eg3d.mapping(torch.randn(len(c), 512).cuda(), c, truncation_psi=.8)
            fakes.append((resize(generator(w, c)[0], SIZE).clamp(-1, 1) * 127).to(torch.int8))
    fakes = torch.cat(fakes)
    net = PoseNet(pretrained=True).cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, args.steps, pct_start=.1)
    step = 0
    while step < args.steps:
        for image, _, cam in loader:
            pick = torch.randint(len(fakes), (args.batch // 2,)).cuda()
            x = torch.cat([resize(image.cuda(), SIZE), fakes[pick].float() / 127])
            x, cam, fix = jitter(x, torch.cat([cam.cuda(), fake_cams[pick]]))
            with torch.autocast('cuda', torch.bfloat16):
                cam_hat, fix_hat = net(augment(x))
            loss = (cam_hat - cam)[:, :12].abs().mean() + 3 * (fix_hat - fix).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            step += 1
            if step % 500 == 0:
                print(f'step {step}  loss {loss.item():.4f}', flush=True)
            if step == args.steps:
                break
    net.eval()
    torch.save(net.state_dict(), args.out)
    result = []
    with torch.no_grad():
        for image, _, cam in DataLoader(test, 100, num_workers=args.workers):
            x, cam, fix = jitter(resize(image.cuda(), SIZE), cam.cuda())
            cam_hat, fix_hat = net(x)
            result.append(torch.stack([*errors(cam_hat, cam), *(fix_hat - fix).abs().T]))
    names = ('view angle (deg)', 'rotation (deg)', 'crop x', 'crop y', 'crop log scale')
    print('median error on 1000 held-out portraits:', {k: round(v.median().item(), 4) for k, v in zip(names, torch.cat(result, 1))})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', help='folder written by prepare_data.py ffhq')
    p.add_argument('out', type=Path, help='file for the weights')
    p.add_argument('--steps', type=int, default=6000, help='training iterations (default %(default)s)')
    p.add_argument('--batch', type=int, default=96, help='portraits per iteration (default %(default)s)')
    p.add_argument('--fakes', type=int, default=10000, help='number of EG3D samples to add (default %(default)s)')
    p.add_argument('--workers', type=int, default=8, help='processes that load images (default %(default)s)')
    main(p.parse_args())
