"""Measure how well the heads match the photos.

    python evaluate.py data/celebahq_test                                    # the released model
    python evaluate.py data/celebahq_test --weights runs/wtri/encoder.pt     # your own

LPIPS      difference to the photo at 256 px (AlexNet), lower is better *
MSE        squared difference to the photo at 512 px, lower is better *
ID         similarity of the face to the photo (CurricularFace), higher is better
ID turned  the same for two new views, 30 degrees to the left and to the right of the front

* Only over pixels that belong to the photo: the crop can reach past its edge.
The time per portrait covers the codes and the first rendering, not the search for the face.
"""
import argparse
import math
import time

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from wtri.assets import load
from wtri.data import Portraits
from wtri.model import load_model, resize
from wtri.generator import orbit
from wtri.irse import FaceID
from wtri.losses import face_area, perceptual_loss
from wtri.tune import tune

METRICS = 'LPIPS', 'MSE', 'ID', 'ID turned'


def now():
    torch.cuda.synchronize()
    return time.time()


def main(args):
    data = Portraits(args.data)
    if args.limit:
        data = Subset(data, range(0, len(data), max(1, len(data) // args.limit)))
    batch = 1 if args.tune else args.batch
    model, perceptual = load_model(args.model, args.weights), perceptual_loss(spatial=True).cuda()
    face = FaceID(layers=101, se=False, affine=False).cuda().eval()
    face.load_state_dict(load('curricularface'))
    torch.manual_seed(0)
    scores, seconds = [], []
    for image, mask, cam in tqdm(DataLoader(data, batch, num_workers=4)):
        image, mask, cam = image.cuda(), mask.cuda(), cam.cuda()
        start = now()
        w = model(image, cam, args.passes)
        generator = tune(model.generator, w, image, mask, cam, args.tune) if args.tune else model.generator
        with torch.no_grad():
            planes = generator.planes(w)
            render = lambda camera: generator.render(planes, w, camera)[0].clamp(-1, 1)
            out = render(cam)
            seconds.append((now() - start) / len(image))

            person = face(face_area(image))
            identity = lambda x: (face(face_area(x)) * person).sum(1)
            left, right = (render(orbit([math.radians(d)] * len(w), 0).cuda()) for d in (30, -30))
            inside, weight = torch.where(mask > 0, out, image), mask / mask.mean((1, 2, 3), True)
            scores.append(torch.stack([
                (perceptual(resize(inside), resize(image)) * resize(weight)).mean((1, 2, 3)),
                ((inside - image).square() * weight).mean((1, 2, 3)),
                identity(out),
                (identity(left) + identity(right)) / 2]))
    means = torch.cat(scores, 1).mean(1).tolist()
    print(f'{len(data)} portraits  ' + '  '.join(f'{name} {value:.4f}' for name, value in zip(METRICS, means)))
    print(f'{sorted(seconds)[len(seconds) // 2]:.3f} seconds per portrait (batch size {batch})')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', help='folder written by prepare_data.py')
    p.add_argument('--model', choices=['encoder', 'diffusion'], default='encoder', help='what finds the codes (default %(default)s)')
    p.add_argument('--weights', help='your own encoder.pt or diffusion.pt (default: the released one)')
    p.add_argument('--passes', type=int, default=5, help='refinement passes of the encoder (default %(default)s)')
    p.add_argument('--tune', type=int, default=0, metavar='STEPS', help='fit the generator to each portrait')
    p.add_argument('--limit', type=int, default=0, help='use only about this many portraits')
    p.add_argument('--batch', type=int, default=8, help='portraits at a time (default %(default)s)')
    main(p.parse_args())
