"""Turn portraits into training or test data: 512 px crops plus one camera per crop.

    python prepare_data.py ffhq      /path/to/ffhq/images1024x1024  data/ffhq            # official crops and cameras
    python prepare_data.py celebahq  /path/to/CelebAMask-HQ         data/celebahq_test   # its 2,824 test portraits
    python prepare_data.py photos    /path/to/any/portraits         data/my_portraits
"""
import argparse
import functools
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from wtri.assets import fetch
from wtri.data import existing, images
from wtri.faces import FaceAligner, crop, crop_box


@functools.lru_cache
def ffhq_points():
    """EG3D's five facial points for every FFHQ image."""
    return json.loads(fetch('ffhq_points').read_text())


def ffhq_part(args):
    """Official EG3D crops for the FFHQ images in one folder or tar file."""
    source, out = args
    cv2.setNumThreads(1)
    for name, image in images(source):
        points = ffhq_points().get(f'{name}.png')
        if points is None or (out / f'{name}.png').exists():
            continue
        # The points refer to a 1500 px version of FFHQ that shows a 1.8 times larger area around the same centre.
        scale = 1.8 * image.shape[0] / 1500
        center, side = crop_box((np.array(points['lm']) - 750) * scale + image.shape[0] / 2)
        Image.fromarray(crop(image, center, side)).save(out / f'{name}.png', compress_level=1)


def prepare_ffhq(source, out, workers):
    ffhq_points()       # download before the workers start
    parts = sorted(source.glob('*.tar')) or sorted(p for p in source.iterdir() if p.is_dir()) or [source]
    with Pool(workers) as pool:
        for _ in tqdm(pool.imap_unordered(ffhq_part, [(p, out) for p in parts]), total=len(parts)):
            pass
    have = {p.name for p in out.glob('*.png')}
    labels = json.loads(fetch('ffhq_cameras').read_text())['labels']
    return {name: cam for name, cam in labels if name in have}


def celebahq_test(folder):
    """CelebA-HQ images that belong to CelebA's test split."""
    rows = [line.split() for line in (folder / 'CelebA-HQ-to-CelebA-mapping.txt').read_text().splitlines()[1:]]
    for i in sorted(int(row[0]) for row in rows if int(row[1]) >= 182637):
        yield from images(folder / 'CelebA-HQ-img' / f'{i}.jpg')


def prepare_photos(photos, out):
    aligner, cameras = FaceAligner(), {}
    for name, image in tqdm(photos):
        found = aligner(image)
        if found is None:
            print(f'{name}: no face found')
            continue
        Image.fromarray(found[0]).save(out / f'{name}.png', compress_level=1)
        cameras[f'{name}.png'] = [round(v, 6) for v in found[1].tolist()]
    return cameras


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.kind == 'ffhq':
        cameras = prepare_ffhq(args.source, args.out, args.workers)
    else:
        cameras = prepare_photos(celebahq_test(args.source) if args.kind == 'celebahq' else images(args.source), args.out)
    (args.out / 'cameras.json').write_text(json.dumps(cameras))
    print(f'{len(cameras)} portraits in {args.out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('kind', choices=['ffhq', 'celebahq', 'photos'])
    p.add_argument('source', type=existing, help='folder with the original images')
    p.add_argument('out', type=Path, help='folder for the crops and cameras.json')
    p.add_argument('--workers', type=int, default=8, help='processes for ffhq (default %(default)s)')
    main(p.parse_args())
