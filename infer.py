"""Turn portrait photos into 3D heads.

    python infer.py photo.jpg                       # writes results/photo.mp4 and results/photo_views.jpg
    python infer.py photos/ --out my_results        # every photo in a folder
    python infer.py photo.jpg --tune 200 --mesh     # closer to the photo, plus a coloured mesh (.ply)
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from wtri.data import existing, images
from wtri.model import load_model
from wtri.faces import FaceAligner, to_tensor
from wtri.generator import orbit, swing
from wtri.mesh import head_mesh, save_glb, save_ply
from wtri.tune import tune


def to_uint8(x):
    """(3, H, W) in [-1, 1] -> (H, W, 3) image."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def save_views(generator, w, image, cam, path, frames):
    """A picture (input, reconstruction, four new views) and a video that starts at the camera of the photo and turns the head."""
    planes = generator.planes(w)
    view = lambda camera: to_uint8(generator.render(planes, w, camera.cuda(), samples=96)[0][0])
    turned = [view(orbit(yaw, 0)) for yaw in (-.6, -.3, .3, .6)]
    imageio.imwrite(f'{path}_views.jpg', np.hstack([to_uint8(image[0]), view(cam), *turned]), quality=95)
    with imageio.get_writer(f'{path}.mp4', fps=30, quality=8, macro_block_size=None) as video:
        for camera in swing(cam[0].cpu(), frames):
            video.append_data(view(camera[None]))


def invert(model, crop, cam, passes=5, steps=0):
    """Crop and camera of a photo -> image, camera, codes, and the generator for them (a tuned copy if `steps` > 0)."""
    image, mask = (t[None].cuda() for t in to_tensor(crop))
    cam = cam[None].cuda()
    w = model(image, cam, passes)
    return image, cam, w, tune(model.generator, w, image, mask, cam, steps) if steps else model.generator


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model, align, name = load_model(args.model, args.weights), FaceAligner(), None
    for name, photo in images(args.photos):
        found = align(photo)
        if found is None:
            print(f'{name}: no face found')
            continue
        image, cam, w, generator = invert(model, *found, args.passes, args.tune)
        save_views(generator, w, image, cam, args.out / name, args.frames)
        if args.mesh or args.glb:
            mesh = head_mesh(generator, w)
            if args.mesh:
                save_ply(mesh, args.out / f'{name}.ply')
            if args.glb:
                save_glb(mesh, args.out / f'{name}.glb')
        print(f'{name}: saved to {args.out}')
    if name is None:
        print(f'{args.photos}: no .jpg, .png or .webp photo found')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('photos', type=existing, help='a photo or a folder')
    p.add_argument('--out', type=Path, default=Path('results'), help='where to write (default %(default)s)')
    p.add_argument('--model', choices=['encoder', 'diffusion'], default='encoder', help='what finds the codes (default %(default)s)')
    p.add_argument('--weights', help='your own encoder.pt or diffusion.pt (default: the released one)')
    p.add_argument('--passes', type=int, default=5, help='refinement passes of the encoder (default %(default)s)')
    p.add_argument('--tune', type=int, default=0, metavar='STEPS', help='fit the generator to each photo, 200 is a good value')
    p.add_argument('--mesh', action='store_true', help='also write the head and the background behind it as a coloured mesh')
    p.add_argument('--glb', action='store_true', help='the same mesh as .glb, for web viewers')
    p.add_argument('--frames', type=int, default=120, help='length of the video at 30 frames per second (default %(default)s)')
    main(p.parse_args())
