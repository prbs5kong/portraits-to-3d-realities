"""From a photo to the generator's input format: an upright 512 px face crop and its camera.

EG3D was trained on crops that place five facial points on a standard 3D face, with cameras from a face
reconstruction network. `FaceAligner` reproduces both with two small networks, so no 3D face model is needed.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet34

from .assets import fetch
from .generator import INTRINSICS

SIZE = 512
FACE_3D = np.array([   # eyes, nose tip and mouth corners (left to right in the image) of the standard face
    [-.31148657, .29036078, .13377953], [.30979887, .28972036, .13179526], [.0032535, -.04617932, .55244243],
    [-.25216928, -.38133916, .22405732], [.24846619, -.38128236, .22235769]])


def crop_box(points):
    """Centre and side length of the EG3D crop for five image points (5, 2)."""
    fit = np.linalg.lstsq(np.c_[FACE_3D, np.ones(5)], points, rcond=None)[0]
    return fit[3], np.linalg.norm(fit[:3], axis=0).mean() * 700 / 300


def upright(points):
    """Unit vector along the face's horizontal axis (the FFHQ alignment rule)."""
    eyes, mouth = points[:2].mean(0), points[3:].mean(0)
    x = (points[1] - points[0]) - (mouth - eyes)[::-1] * [-1, 1]
    return x / np.linalg.norm(x)


def crop(image, center, side, axis=(1, 0)):
    """Cut a rotated square out of an RGB image. Returns RGBA; alpha is 0 where the square leaves the photo."""
    shrink = max(1, side / (2 * SIZE))
    if shrink > 1:   # reduce large photos first, so that the warp does not alias
        image = cv2.resize(image, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]
    center, scale = np.asarray(center) / shrink, side / shrink / (2 * SIZE)
    rot = np.array([[axis[0], -axis[1]], [axis[1], axis[0]]]) * scale
    warp = np.c_[rot, center - .5 - rot @ [SIZE - .5, SIZE - .5]]
    args = dict(M=warp, dsize=(2 * SIZE, 2 * SIZE))
    rgb = cv2.warpAffine(image, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101, **args)
    alpha = cv2.warpAffine(np.full((h, w), 255, np.uint8), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, **args)
    rgba = cv2.resize(np.dstack([rgb, alpha]), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    rgba[..., 3] = (rgba[..., 3] == 255) * 255
    return rgba


class PoseNet(nn.Module):
    """Predicts the camera of a face crop, and how far the crop is off the standard framing."""

    def __init__(self, pretrained=False):
        super().__init__()
        self.net = resnet34(weights='IMAGENET1K_V1' if pretrained else None)
        self.net.fc = nn.Linear(512, 12)

    def forward(self, x):
        """RGB in [-1, 1] -> camera (N, 25) and crop correction (N, 3): centre shift and log scale."""
        # The sharpness and the borders of a training crop give away how it was zoomed, so the network must not see them.
        x = F.interpolate(x, (192, 192), mode='bilinear', antialias=True)[..., 29:-29, 29:-29]
        out = self.net(F.interpolate(x, (224, 224), mode='bilinear')).float()
        # Rotation from two axes near (1, 0, 0) and (0, -1, 0); position on a sphere of radius 2.7.
        x_axis = F.normalize(out[:, :3] + out.new_tensor([1, 0, 0]), dim=1)
        y_axis = out[:, 3:6] + out.new_tensor([0, -1, 0])
        y_axis = F.normalize(y_axis - (x_axis * y_axis).sum(1, True) * x_axis, dim=1)
        position = 2.7 * F.normalize(out[:, 6:9] + out.new_tensor([0, 0, 1]), dim=1)
        pose = torch.stack([x_axis, y_axis, torch.cross(x_axis, y_axis, dim=1), position], 2)
        bottom = out.new_tensor([0, 0, 0, 1] + INTRINSICS).expand(len(out), 13)
        return torch.cat([pose.flatten(1), bottom], 1), out[:, 9:] / 10


class FaceAligner:
    def __init__(self, device='cuda'):
        self.device = device
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        self.detector = cv2.FaceDetectorYN.create(str(fetch('yunet')), '', (320, 320), score_threshold=.6)
        self.posenet = PoseNet().to(device).eval()
        self.posenet.load_state_dict(torch.load(fetch('posenet'), map_location=device, weights_only=True))

    def detect(self, image):
        """Five points (5, 2) of the largest face in an RGB image, or None."""
        for size in (640, 320):   # the smaller size finds faces that fill the whole photo
            scale = size / max(image.shape[:2])
            small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            self.detector.setInputSize(small.shape[1::-1])
            faces = self.detector.detect(small[..., ::-1].copy())[1]
            if faces is not None:
                return max(faces, key=lambda f: f[2] * f[3])[4:14].reshape(5, 2) / scale

    @torch.no_grad()
    def __call__(self, image, rounds=3):
        """RGB photo (H, W, 3) -> RGBA crop (512, 512, 4) and camera (25,), or None if there is no face."""
        points = self.detect(image)
        if points is None:
            return None
        axis = upright(points)
        turn = np.array([axis, [-axis[1], axis[0]]])          # image -> upright frame
        center, side = crop_box(points @ turn.T)
        center = turn.T @ center
        for i in range(rounds):
            rgba = crop(image, center, side, axis)
            cam, fix = self.posenet(to_tensor(rgba)[0][None].to(self.device))
            if i < rounds - 1:
                dx, dy, zoom = fix[0].cpu().numpy()
                center, side = center + turn.T @ [dx * side, dy * side], side * np.exp(zoom)
        return rgba, cam[0].cpu()


def to_tensor(rgba):
    """uint8 (H, W, 3 or 4) -> RGB in [-1, 1] and a mask of the pixels that come from the photo."""
    t = torch.from_numpy(np.ascontiguousarray(rgba)).permute(2, 0, 1)
    rgb = t[:3].float() / 127.5 - 1
    return rgb, (t[3:] > 0).float() if len(t) == 4 else torch.ones_like(rgb[:1])
