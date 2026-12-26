"""Reading photos, and the portrait crops with cameras that prepare_data.py writes."""
import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .faces import to_tensor

SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp'}
HELD_OUT = 1000     # the last portraits of a training folder are only used for testing


def existing(path):
    """Type of command line arguments that must be a file or folder."""
    if not Path(path).exists():
        raise argparse.ArgumentTypeError(f'{path} does not exist')
    return Path(path)


def read(file):
    return np.array(ImageOps.exif_transpose(Image.open(file)).convert('RGB'))


def images(folder):
    """Every image below `folder`, also inside .tar files: (name without suffix, RGB array)."""
    for path in [folder] if folder.is_file() else sorted(folder.rglob('*')):
        if path.suffix == '.tar':
            with tarfile.open(path) as tar:
                for m in tar:
                    if Path(m.name).suffix.lower() in SUFFIXES:
                        yield Path(m.name).stem, read(io.BytesIO(tar.extractfile(m).read()))
        elif path.suffix.lower() in SUFFIXES:
            yield path.stem, read(path)


def mirror(cam):
    """Camera of the horizontally flipped portrait."""
    sign = torch.ones(25)
    sign[[1, 2, 3, 4, 8]] = -1
    return cam * sign


class Portraits(torch.utils.data.Dataset):
    """Items are the image in [-1, 1], the mask of pixels that come from the photo, and the camera."""

    def __init__(self, folder, items=None, flip=False):
        self.folder, self.flip = Path(folder), flip
        self.items = items or sorted(json.loads((self.folder / 'cameras.json').read_text()).items())

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, cam = self.items[i]
        image, mask = to_tensor(np.array(Image.open(self.folder / name)))
        cam = torch.tensor(cam)
        if self.flip and torch.rand(()) < .5:
            image, mask, cam = image.flip(-1), mask.flip(-1), mirror(cam)
        return image, mask, cam


def split(folder):
    """Training portraits (flipped at random) and held-out portraits."""
    items = Portraits(folder).items
    if len(items) < 2 * HELD_OUT:
        raise SystemExit(f'{folder} has {len(items)} portraits, but training needs at least {2 * HELD_OUT}')
    return Portraits(folder, items[:-HELD_OUT], flip=True), Portraits(folder, items[-HELD_OUT:])
