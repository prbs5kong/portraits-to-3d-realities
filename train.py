"""Train the encoder.

    python train.py data/ffhq runs/wtri                                    # the full method
    python train.py data/ffhq runs/baseline --space wplus --cycle 0        # ReStyle in W+

Run the same command again to continue from the last checkpoint.
"""
import argparse
import copy
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from wtri.data import split
from wtri.model import Inverter, resize
from wtri.generator import orbit
from wtri.losses import ReconstructionLoss


def cycle_loss(model, w, w_before):
    """L_cyc: seen from a random camera, the same refinement pass should give the same codes (Eq. 3)."""
    n = len(w)
    cam = orbit(torch.rand(n) * 1.4 - .7, torch.rand(n) * .7 - .35).cuda()
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        view, view_before = (resize(model.generator(v, cam, rays=64)[0].float()) for v in (w, w_before))
    return (w - model.refine(view, w_before, view_before)).abs().mean()


def train_step(model, criterion, image, mask, cam, args, rays):
    """Refine the codes a few times and add up the gradients of every pass. Returns the loss terms of the last one."""
    small = resize(image)
    w, rendering = model.average(cam)
    cycle, cycle_pass = 0, torch.randint(args.passes, ()).item()    # to save time, L_cyc looks at one random pass
    for i in range(args.passes):
        w_before = w.detach()
        w = model.refine(small, w_before, rendering)
        with torch.autocast('cuda', torch.bfloat16):
            out, raw = model.generator(w, cam, rays=rays)
        loss, terms = criterion(w, model.generator.w_avg, out, raw, image, mask)
        if args.cycle and i == cycle_pass:
            term = cycle_loss(model, w, w_before)
            loss, cycle = loss + args.cycle * term, term.item()
        loss.backward()
        rendering = resize(out.detach())
    return dict(terms, cycle=cycle)


@torch.no_grad()
def update(ema, encoder, decay):
    """Move the running average of the weights towards the current weights."""
    for average, current in zip(ema.state_dict().values(), encoder.state_dict().values()):
        average.lerp_(current, 1 - decay) if average.is_floating_point() else average.copy_(current)


@torch.no_grad()
def freeze_norm(encoder, ema):
    """From now on the batch normalization uses fixed averages, because a single photo has no batch to normalize with."""
    encoder.eval()
    for buffer, average in zip(encoder.buffers(), ema.buffers()):
        buffer.copy_(average)


@torch.no_grad()
def preview(model, encoder, batch, path):
    """Input, reconstruction and two new views for a few held-out portraits."""
    image, _, cam = (t.cuda() for t in batch)
    current, model.encoder = model.encoder, encoder
    w = model(image, cam)
    model.encoder = current
    views = [model.generator(w, c)[0] for c in (cam, orbit([-.5] * len(w), 0).cuda(), orbit([.5] * len(w), 0).cuda())]
    save_image(torch.cat([resize(v) for v in (image, *views)]) * .5 + .5, path, nrow=len(w))


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    train, test = split(args.data)
    loader = DataLoader(train, args.batch, shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=True)
    examples = next(iter(DataLoader(test, min(args.batch, 8))))
    model = Inverter(args.space).cuda()
    for part in filter(None, (model.encoder.backbone, model.encoder.superres)):
        part.trunk.start_from_arcface()
    ema = copy.deepcopy(model.encoder).eval().requires_grad_(False)
    criterion = ReconstructionLoss().cuda()
    opt = torch.optim.Adam(model.encoder.parameters(), args.lr, betas=(.9, .99))
    step, last = 0, args.out / 'last.pt'
    if last.exists():
        state = torch.load(last, map_location='cuda', weights_only=True)
        model.encoder.load_state_dict(state['encoder'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        step = state['step']
        del state
        print(f'continuing from step {step}')

    logs, clock = [], time.time()
    while step < args.steps:
        for batch in loader:
            image, mask, cam = (t.cuda(non_blocking=True) for t in batch)
            progress = step / args.steps
            fast = progress < args.fast
            if not fast and model.encoder.training:
                freeze_norm(model.encoder, ema)
            for group in opt.param_groups:      # short warm-up, then cosine decay
                group['lr'] = args.lr * min(1, (step + 1) / 500) * (.02 + .98 * (1 + math.cos(math.pi * progress)) / 2)
            logs.append(train_step(model, criterion, image, mask, cam, args, rays=64 if fast else 128))
            torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.)
            opt.step()
            opt.zero_grad()
            step += 1
            update(ema, model.encoder, min(.999, step / (step + 100)))

            if step % 100 == 0:
                means = '  '.join(f'{k} {sum(log[k] for log in logs) / len(logs):.4f}' for k in logs[0])
                print(f'step {step}  {means}  {(time.time() - clock) / len(logs):.2f} s/step', flush=True)
                logs, clock = [], time.time()
            if step % args.save_every == 0 or step == args.steps:
                preview(model, ema, examples, args.out / f'preview_{step:06d}.jpg')
                state = dict(encoder=model.encoder.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step)
                torch.save(state, args.out / 'last.tmp')
                (args.out / 'last.tmp').replace(last)
                weights = {k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}
                torch.save(dict(space=args.space, step=step, encoder=weights), args.out / 'encoder.pt')
            if step == args.steps:
                break


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', help='folder written by prepare_data.py')
    p.add_argument('out', type=Path, help='folder for checkpoints and previews')
    p.add_argument('--space', choices=['wtri', 'wplus'], default='wtri', help='wtri: own codes for every tri-plane, wplus: baseline')
    p.add_argument('--cycle', type=float, default=.5, help='weight of L_cyc, 0 turns it off (default %(default)s)')
    p.add_argument('--passes', type=int, default=3, help='refinement passes per training step (default %(default)s)')
    p.add_argument('--steps', type=int, default=40000, help='training steps (default %(default)s)')
    p.add_argument('--batch', type=int, default=8, help='portraits per step (default %(default)s)')
    p.add_argument('--lr', type=float, default=2e-4, help='learning rate (default %(default)s)')
    p.add_argument('--fast', type=float, default=.3, help='share of the training with 64 x 64 instead of 128 x 128 rays and with batch statistics (default %(default)s)')
    p.add_argument('--workers', type=int, default=6, help='processes that load images (default %(default)s)')
    p.add_argument('--save_every', type=int, default=1000, help='steps between checkpoints (default %(default)s)')
    main(p.parse_args())
