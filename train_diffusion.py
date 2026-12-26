"""Train the diffusion model (Denoiser in wtri/model.py). It is an extra that is not in the paper.

    python train_diffusion.py data/ffhq runs/diffusion --weights runs/wtri/encoder.pt

First the trained encoder finds the codes of all portraits (saved in codes.pt). Then the diffusion model learns to turn
noise into these codes while it looks at the photo.
"""
import argparse
import copy
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from train import update
from wtri.data import split
from wtri.model import Denoiser, load_model, resize


class Photos(Dataset):
    """Only the image of each portrait, with its number."""

    def __init__(self, portraits):
        self.portraits = portraits

    def __len__(self):
        return len(self.portraits)

    def __getitem__(self, i):
        return i, self.portraits[i][0]


@torch.no_grad()
def find_codes(portraits, args):
    """(N, 27, 512) codes, found by the trained encoder."""
    model = load_model('encoder', args.weights)
    loader = DataLoader(portraits, 16, num_workers=args.workers)
    return torch.cat([model(image.cuda(), cam.cuda(), args.passes).half().cpu() for image, _, cam in tqdm(loader)])


def diffusion_loss(denoiser, photo, codes):
    """Mix the codes with a random amount of noise and predict the clean codes."""
    clean = (codes.float() - denoiser.mean) / denoiser.std
    t = torch.rand(len(clean), device=clean.device)
    noisy = torch.lerp(torch.randn_like(clean), clean, t.view(-1, 1, 1))
    with torch.autocast('cuda', torch.bfloat16):
        guess = denoiser(noisy, t, denoiser.look(photo)).float()
    return (guess - clean).square().mean()


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    train, test = split(args.data)
    train.flip = False
    if not (args.out / 'codes.pt').exists():
        torch.save([find_codes(part, args) for part in (train, test)], args.out / 'codes.pt')
    codes, test_codes = (c.cuda() for c in torch.load(args.out / 'codes.pt', weights_only=True))

    denoiser = Denoiser().cuda()
    denoiser.trunk.start_from_arcface()
    denoiser.mean.copy_(codes.float().mean(0))
    denoiser.std.copy_(codes.float().std(0).clamp(min=.01))     # some codes hardly change from face to face
    ema = copy.deepcopy(denoiser).eval().requires_grad_(False)
    opt = torch.optim.AdamW(denoiser.parameters(), args.lr, betas=(.9, .95), weight_decay=.05)
    loader = DataLoader(Photos(train), args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    test_loader = DataLoader(Photos(test), 100, num_workers=args.workers)
    step, losses, best, clock = 0, [], math.inf, time.time()
    while step < args.steps:
        for i, image in loader:
            for group in opt.param_groups:      # short warm-up, then cosine decay
                group['lr'] = args.lr * min(1, (step + 1) / 1000) * (1 + math.cos(math.pi * step / args.steps)) / 2
            loss = diffusion_loss(denoiser, resize(image.cuda()), codes[i.cuda()])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.)
            opt.step()
            opt.zero_grad()
            losses.append(loss.item())
            step += 1
            update(ema, denoiser, min(.9995, step / (step + 100)))
            if step % 1000 == 0 or step == args.steps:
                torch.manual_seed(0)            # the same noise every time
                with torch.no_grad():
                    held_out = [diffusion_loss(ema, resize(x.cuda()), test_codes[j.cuda()]).item() for j, x in test_loader]
                torch.seed()
                held_out = sum(held_out) / len(held_out)
                print(f'step {step}  loss {sum(losses) / len(losses):.4f}  held out {held_out:.4f}  {(time.time() - clock) / len(losses):.3f} s/step', flush=True)
                losses, clock = [], time.time()
                if held_out < best:             # keep the weights that do best on the held-out portraits
                    best = held_out
                    weights = {k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}
                    torch.save(dict(space='wtri', step=step, denoiser=weights), args.out / 'diffusion.pt')
            if step == args.steps:
                break


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', help='folder written by prepare_data.py ffhq')
    p.add_argument('out', type=Path, help='folder for codes.pt and diffusion.pt (codes.pt is reused, so take a new folder for another encoder)')
    p.add_argument('--weights', help='encoder.pt from train.py (default: the released one)')
    p.add_argument('--passes', type=int, default=5, help='refinement passes of the encoder (default %(default)s)')
    p.add_argument('--steps', type=int, default=40000, help='training steps (default %(default)s)')
    p.add_argument('--batch', type=int, default=64, help='portraits per step (default %(default)s)')
    p.add_argument('--lr', type=float, default=2e-4, help='learning rate (default %(default)s)')
    p.add_argument('--workers', type=int, default=12, help='processes that load images (default %(default)s)')
    main(p.parse_args())
