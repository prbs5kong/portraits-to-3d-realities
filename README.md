# From 2D Portraits to 3D Realities

**Advancing GAN Inversion for Enhanced Image Synthesis**<br>
[Wonseok Oh](https://prbs5kong.github.io)\*, Youngjoo Jo\* (equal contribution)<br>
CVPR 2024 Workshop on Learning 3D with Multi-View Supervision, oral

[Project page](https://prbs5kong.github.io/portraits-to-3d-realities) |
[Paper](https://openaccess.thecvf.com/content/CVPR2024W/3DMV/papers/Oh_From_2D_Portraits_to_3D_Realities_Advancing_GAN_Inversion_for_CVPRW_2024_paper.pdf) |
[Weights](https://github.com/prbs5kong/portraits-to-3d-realities/releases/tag/v1.0) |
[Citation](#citation)

One portrait photo goes in, a 3D head comes out.

![Photos in the top row, turning 3D heads from the encoder below them, and the same heads after tuning in the bottom row](docs/assets/turning.webp)

Each column is one person. The heads start at the camera of the photo and then turn. **Top:** the photo. **Middle:** the 3D
head from our encoder, 0.17 seconds per photo. **Bottom:** the same with `--tune 200`, which also fits the generator to that
one photo and takes 11 seconds ([more about the two](#encoder-and-tuning)).

An encoder finds the latent codes of the photo for a frozen 3D GAN ([EG3D](https://github.com/NVlabs/eg3d)), which can then
show the head from other angles. The paper adds two ideas to the [ReStyle](https://github.com/yuval-alaluf/restyle-encoder)
encoder:

- **W<sub>tri</sub>**, a latent space made for EG3D. Each of its three feature planes gets its own codes, and so does the
  super-resolution.
- **A cycle loss.** In training, the head is turned to a random camera, and the encoder has to find the same codes again.

This is a clean rewrite of the paper's method, trained again. The [results](#results) list its own numbers next to those of
the paper, and [below](#what-differs-from-the-paper) you find what we changed.

## Quick start

You need an NVIDIA GPU with 6 GB of memory (8 GB for `--tune`) and Python 3.9 or newer.

```bash
git clone https://github.com/prbs5kong/portraits-to-3d-realities
cd portraits-to-3d-realities
pip install -r requirements.txt

python infer.py examples    # or your own photo (.jpg, .png, .webp), or a folder of photos
python infer.py examples --tune 200 --out results/tuned    # closer to the photo, but slower
```

The first run downloads the weights (1.2 GB) to `weights/`, or to the folder in the environment variable
`WTRI_HOME`. For each photo you get a video that starts at the camera of the photo and turns the head, and a picture with
the input, the reconstruction and four new views. Both are in `results/`. Rendering the video takes longer than finding the
codes.

| Option | What it does |
|---|---|
| `--tune 200` | also [fit the generator to the photo](#encoder-and-tuning) |
| `--mesh` | also write the head and the background behind it as a coloured mesh (`.ply`) |
| `--out folder` | where to write the results |

From Python:

```python
from wtri.data import read
from wtri.model import load_model
from wtri.faces import FaceAligner, to_tensor
from wtri.generator import orbit

align, model = FaceAligner(), load_model()
crop, camera = align(read('photo.jpg'))
image = to_tensor(crop)[0][None].cuda()

codes = model(image, camera[None].cuda())                           # (1, 27, 512)
side = model.generator(codes, orbit(yaw=0.5, pitch=0).cuda())[0]    # (1, 3, 512, 512)
```

## Encoder and tuning

The two turning rows at the top come from the same photos, the same cameras and the same codes. They differ in the generator.

**The encoder** is the method of the paper. It was trained once, on many portraits. For a new photo it only has to pick the
codes, and the generator stays as it is. This is fast and works for any number of photos, but details can get lost, such as the
brim of a hat or the letters on a cap.

**Tuning** (`--tune 200`) follows [PTI](https://github.com/danielroich/PTI), pivotal tuning inversion. It keeps the codes from
the encoder and trains the generator itself for 200 steps on your one photo. In other words, it overfits to that photo on
purpose, and this is why the bottom row looks so much more like the person. It has its price:

- Every photo needs its own training, 11 seconds instead of 0.17 seconds.
- The tuned generator is only good for this one photo.
- One photo does not show the head from the side. Views close to the photo gain the most, and light and shadow of the photo can
  stick to the face when it turns.

The original PTI first spends hundreds of steps on finding the codes. Here the encoder has already found them. We also use a higher
learning rate (0.002 instead of 0.0003) and do not stop early, so `--tune` fits the photo more closely than PTI does.

Take the encoder when you have many photos or little time, and add `--tune` when one photo has to look right.

## Results

Reconstruction of the 2,824 test portraits of CelebA-HQ:

| | LPIPS ↓ | ID ↑ | Time per photo |
|---|---|---|---|
| **Encoder** | **0.20** | **0.56** | 0.17 seconds |
| **Encoder with `--tune 200`** | **0.01** | **0.88** | 11 seconds |
| *In the paper:* ReStyle | 0.25 | 0.35 | 0.54 seconds |
| *In the paper:* our encoder | 0.22 | 0.36 | 0.54 seconds |
| *In the paper:* PTI | 0.10 | 0.57 | 457 seconds |

LPIPS says how much the picture differs from the photo, and ID how similar the face is. The upper two rows were measured with
this code on one RTX PRO 6000 (`--tune` on 202 of the portraits), the lower three are from Table 1 of the paper. PTI and
`--tune` are scored on the same photo that they fit the generator to. The time does not include finding the face in the photo.

## Training

**1. Data.** Get the 1024 px images of [FFHQ](https://github.com/NVlabs/ffhq-dataset), and
[CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) for testing. Then cut out the faces:

```bash
python prepare_data.py ffhq      /path/to/images1024x1024  data/ffhq
python prepare_data.py celebahq  /path/to/CelebAMask-HQ    data/celebahq_test
```

To use other portraits, run `python prepare_data.py photos /path/to/folder data/mine`. You need at least 2000 of them.
Training sets the last 1000 aside for previews. `evaluate.py` scores all portraits of a folder, so give it a folder that was
not used for training.

**2. Train and test.**

```bash
python train.py data/ffhq runs/wtri
python evaluate.py data/celebahq_test --weights runs/wtri/encoder.pt
python infer.py photo.jpg --weights runs/wtri/encoder.pt
```

The default 40,000 steps take about a day and 48 GB of memory on one RTX PRO 6000. With less memory, use a smaller
`--batch`. Every 1000 steps you get a checkpoint and a preview picture, and the same command continues a stopped run.

For the ablations of the paper, add these options to `train.py` and use a new output folder:

| Options | Setting in the paper |
|---|---|
| `--space wplus --cycle 0` | ReStyle in the W+ space (baseline) |
| `--cycle 0` | W<sub>tri</sub> without the cycle loss |

The network that finds the camera of a photo has its own script: `python train_posenet.py data/ffhq weights/posenet.pt`.
You only need it if you want to replace the released one.

## The code

| File | What is in it |
|---|---|
| `wtri/generator.py` | EG3D driven by W<sub>tri</sub> codes: the last style block runs once for each of the three planes, each time with its own codes |
| `wtri/model.py` | the encoders with their refinement loop |
| `wtri/losses.py` | reconstruction loss (Eq. 1). The cycle loss (Eq. 3) is in `train.py` |
| `wtri/irse.py` | the ResNet used by the encoders and for face recognition |
| `wtri/data.py` | reads photos and prepared portraits |
| `wtri/faces.py` | from a photo to an aligned crop and its camera |
| `wtri/tune.py`, `wtri/mesh.py` | `--tune` and `--mesh` |
| `wtri/assets.py` | list of the downloads (torchvision gets AlexNet and ResNet-34 by itself) |

## What differs from the paper

- Training uses three refinement passes per step instead of five. At test time it is five, as in the paper.
- The cycle loss picks any camera within 40 degrees to the side and 20 degrees up or down, not one of 120 fixed cameras, and
  looks at one of the three passes per step, at 64 x 64 rays.
- The first 30% of the training is a fast start with 64 x 64 instead of 128 x 128 rays. After that, the batch normalization is
  frozen, as at test time.
- The L2 loss also compares the raw rendering before the super-resolution.
- Our LPIPS counts only the pixels that belong to the photo, because the crop can reach past its edge.
- The camera of a photo comes from a small network of our own (`PoseNet` in `wtri/faces.py`) instead of Deep3DFaceRecon, so
  there is no 3D face model to install.

## License

Our code is under the [MIT license](LICENSE). EG3D and its weights, which the code downloads, come from NVIDIA and are for
[non-commercial use only](https://github.com/NVlabs/eg3d/blob/main/LICENSE.txt). Our own weights were trained on
[FFHQ](https://github.com/NVlabs/ffhq-dataset) and have the license of that dataset,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which does not allow commercial use either.

The photos at the top are from FFHQ and free to use (public domain or CC0). From left to right, they are by
[Patou Uhlmann](https://www.flickr.com/photos/patouuhlmann/29020315740/), [S.C. Air National Guard](https://www.flickr.com/photos/thescang/8183161613/), [Edgar Caraballo](https://www.flickr.com/photos/37569582@N00/41681062711/), [Milwaukee VA Medical Center](https://www.flickr.com/photos/milwaukeeva/24077365968/), [trungphuly1](https://www.flickr.com/photos/137270037@N05/26421245677/), [Michael Bull](https://www.flickr.com/photos/bullseyeshots/42300242981/) and [NICK](https://www.flickr.com/photos/101789297@N08/32763703362/).

We build on [EG3D](https://github.com/NVlabs/eg3d), [ReStyle](https://github.com/yuval-alaluf/restyle-encoder),
[pSp](https://github.com/eladrich/pixel2style2pixel), [PTI](https://github.com/danielroich/PTI),
[Deep3DFaceRecon](https://github.com/sicxu/Deep3DFaceRecon_pytorch), [InsightFace_Pytorch](https://github.com/TreB1eN/InsightFace_Pytorch),
[CurricularFace](https://github.com/HuangYG123/CurricularFace), [MoCo](https://github.com/facebookresearch/moco),
[LPIPS](https://github.com/richzhang/PerceptualSimilarity) and [YuNet](https://github.com/opencv/opencv_zoo).

## Citation

If the code or the paper helps your work, please cite:

```bibtex
@InProceedings{Oh_2024_CVPR,
  author    = {Oh, Wonseok and Jo, Youngjoo},
  title     = {From 2D Portraits to 3D Realities: Advancing GAN Inversion for Enhanced Image Synthesis},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  month     = {June},
  year      = {2024},
  pages     = {737-746}
}
```
