"""Downloads the pretrained networks on first use, into weights/ or the folder in the environment variable WTRI_HOME."""
import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path

import torch

ROOT = Path(os.environ.get('WTRI_HOME', Path(__file__).resolve().parent.parent / 'weights'))
RELEASE = 'https://github.com/prbs5kong/portraits-to-3d-realities/releases/download/v1.0/'
DRIVE = 'https://drive.usercontent.google.com/download?export=download&confirm=t&id='
EG3D_COMMIT = '7cf1fd1e99e1061e8b6ba850f91c94fe56e7afe4'

FILES = {   # name: (file, sha256, url)
    'eg3d': ('ffhqrebalanced512-128.pkl', '7f418947f38202a3c4c9de6e18d0617b380dd5e42c21ba78efe8cc235fde44a7',
             'https://api.ngc.nvidia.com/v2/models/nvidia/research/eg3d/versions/1/files/ffhqrebalanced512-128.pkl'),
    'yunet': ('yunet.onnx', '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
              'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'),
    'encoder': ('encoder.pt', 'a021f5c63de5f72154c1c960f7aef9619040a07093f56cbee576fd7cc7599c07',
                RELEASE + 'encoder.pt'),
    'diffusion': ('diffusion.pt', 'fae099bf83d200986d75e5339e5e70a93037dbacff2f70068ec500f7eba09b0e',
                  RELEASE + 'diffusion.pt'),
    'posenet': ('posenet.pt', '8d46819d35b1ad9d6171055b08cb7bdc387db9b54ae587feffdf4ecd9faefb6d',
                RELEASE + 'posenet.pt'),
    'ffhq_points': ('ffhq_points.json', '3bbf10696667c88513c440c6442cb2c63e237a984186802408ac4076f496d89c',
                    DRIVE + '1KdVf2lIepGECRaANGhfuR7mDpJ5nfb9K'),
    'ffhq_cameras': ('ffhq_cameras.json', 'd15330d3b16b5d05a66b4cac7452e19a900ae393944c83b638e39c539d3cd242',
                     DRIVE + '14mzYD1DxUjh7BGgeWKgXtLHWwvr-he1Z'),
    'ir_se50': ('ir_se50.pth', 'a035c768259b98ab1ce0e646312f48b9e1e218197a0f80ac6765e88f8b6ddf28',
                DRIVE + '1KW7bjndL3QG3sxBbZxreGHigcCCpsDgn'),
    'curricularface': ('curricularface.pth', '031ea0f7ba5f46905980cc446f0bbf9539e361246bff95f7077efffe2f110e04',
                       DRIVE + '1f4IwVa2-Bn9vWLwB-bUwm53U_MlvinAj'),
    'moco': ('moco_v2_800ep.pth.tar', '5e4a3fd7178a95837c0ad71c265ed5f477d271e753ba505b6b6a5e86829eeb7e',
             'https://dl.fbaipublicfiles.com/moco/moco_checkpoints/moco_v2_800ep/moco_v2_800ep_pretrain.pth.tar'),
}


def download(url, path, digest=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    part, sha = path.with_name(path.name + '.part'), hashlib.sha256()
    print(f'downloading {path.name} ...', flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'python'})) as r, open(part, 'wb') as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            sha.update(chunk)
    if digest and sha.hexdigest() != digest:
        part.unlink()
        raise RuntimeError(f'{path.name} did not download correctly, please try again. If it keeps failing, get it from\n{url}\nand save it as {path}')
    part.rename(path)


def fetch(name):
    """Path of a file in FILES, downloaded if it is not there yet."""
    file, digest, url = FILES[name]
    if not (ROOT / file).exists():
        download(url, ROOT / file, digest)
    return ROOT / file


def load(name):
    """The weights in one of the FILES. New versions of PyTorch read the old file format only with weights_only=False."""
    path = fetch(name)
    return torch.load(path, map_location='cpu', weights_only=zipfile.is_zipfile(path))


def eg3d_source():
    """NVIDIA's EG3D code at a fixed commit (needed to unpickle the generator)."""
    folder = ROOT / f'eg3d-{EG3D_COMMIT}' / 'eg3d'
    if not folder.exists():
        download(f'https://github.com/NVlabs/eg3d/archive/{EG3D_COMMIT}.zip', ROOT / 'eg3d.zip')
        with zipfile.ZipFile(ROOT / 'eg3d.zip') as z:
            z.extractall(ROOT)
    return folder
