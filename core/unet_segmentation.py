"""
Optional deep-learning segmentation: a U-Net trained by the project author.

This is the only machine-learning component of NeuroSeg and it is optional.
The four classical algorithms never need it. The U-Net is used only when
both of these are present:

* the Python packages ``torch`` and ``segmentation-models-pytorch``
  (``pip install -r requirements-ai.txt``);
* the trained weights file, ``models/model.pth`` (or ``models/unet_lgg.pth``,
  or the path in the environment variable ``NEUROSEG_UNET_MODEL``).

Model (as trained on the Kaggle LGG Segmentation dataset):
    smp.Unet("resnet34", in_channels=3, classes=1), weights saved as a state_dict.
    Input: 3-channel 256x256 image, values scaled to 0-1 (pixel / 255), CHW.
    Output: one logit per pixel; sigmoid(logit) > threshold is a candidate.

The LGG .tif slices store three MRI sequences (pre-contrast, FLAIR,
post-contrast) as the three channels. Other inputs (gray PNG, a NIfTI slice)
are copied into all three channels, which the model never saw in training,
so results on such images are outside what the reported Dice describes.
Like every other algorithm in NeuroSeg, the output is a candidate region for
expert review, never a diagnosis.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import config
from core.errors import NeuroSegError, ParameterError
from core.models import WorkingImage
from utils.image_utils import to_uint8

INPUT_SIZE = 256


class ModelUnavailableError(NeuroSegError):
    """The U-Net cannot run: a package or the weights file is missing."""


@dataclass(frozen=True)
class UNetParams:
    threshold: float = 0.5           # probability above which a pixel is a candidate
    restrict_to_brain: bool = False  # keep only pixels inside the brain region
    channel_order: str = "rgb"       # "rgb" or "bgr": must match how training images were read

    def __post_init__(self) -> None:
        if not 0.05 <= float(self.threshold) <= 0.95:
            raise ParameterError("The U-Net probability threshold must be between 0.05 and 0.95.")
        if self.channel_order not in ("rgb", "bgr"):
            raise ParameterError("Channel order must be 'rgb' or 'bgr'.")


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------
def model_path() -> Path | None:
    """The weights file to use, or None if none exists."""
    env = os.environ.get("NEUROSEG_UNET_MODEL")
    candidates = [Path(env)] if env else []
    candidates += [config.MODELS_DIR / name for name in config.UNET_MODEL_FILES]
    for path in candidates:
        if path.is_file():
            return path
    return None


def availability() -> tuple[bool, str]:
    """(True, '') if the U-Net can run, else (False, reason for the user)."""
    try:
        import segmentation_models_pytorch  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False, ("The AI (U-Net) option needs PyTorch. Install it with "
                       "`pip install -r requirements-ai.txt`, then restart the app.")
    if model_path() is None:
        return False, (f"The trained U-Net weights were not found. Put model.pth in the "
                       f"'{config.MODELS_DIR.name}' folder of NeuroSeg, then restart the app.")
    return True, ""


def is_available() -> bool:
    return availability()[0]


@lru_cache(maxsize=2)
def _load(path: str, mtime: float):
    """Build the network and load the weights on the CPU (cached per file version)."""
    import segmentation_models_pytorch as smp
    import torch

    net = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any failure here is a bad file for the user
        raise ModelUnavailableError(f"The U-Net weights file could not be read ({exc}).") from exc
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    state = {k.removeprefix("module."): v for k, v in state.items()}
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ModelUnavailableError(
            "model.pth does not match smp.Unet('resnet34', in_channels=3, classes=1)."
        ) from exc
    net.eval()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    return net


def _network():
    ok, why = availability()
    if not ok:
        raise ModelUnavailableError(why)
    path = model_path()
    return _load(str(path), path.stat().st_mtime)


# ---------------------------------------------------------------------------
# Input and inference
# ---------------------------------------------------------------------------
def model_input(image: WorkingImage) -> tuple[np.ndarray, str]:
    """
    The 3-channel uint8 image the network sees, and how it was formed.

    A 2D colour/multichannel file (such as an LGG .tif) is used as stored,
    all three channels; anything else is the working slice repeated 3 times.
    """
    src = image.source
    data = src.data
    if (not src.is_volume and data.ndim == 3 and data.shape[2] >= 3
            and data.shape[:2] == image.pixels.shape):
        rgb = data[:, :, :3]
        if rgb.dtype != np.uint8:
            lo, hi = float(rgb.min()), float(rgb.max())
            rgb = np.zeros(rgb.shape, np.uint8) if hi <= lo else to_uint8((rgb - lo) / (hi - lo))
        return np.ascontiguousarray(rgb), "three channels of the file"
    gray = to_uint8(image.pixels)
    return np.dstack([gray, gray, gray]), "working slice copied into three channels"


def predict_probability(rgb: np.ndarray, channel_order: str = "rgb") -> np.ndarray:
    """Per-pixel probability (float32, same height and width as `rgb`)."""
    import torch

    h, w = rgb.shape[:2]
    x = rgb[:, :, ::-1] if channel_order == "bgr" else rgb
    x = cv2.resize(np.ascontiguousarray(x), (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(x.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        prob = torch.sigmoid(_network()(tensor))[0, 0].numpy().astype(np.float32)
    if (h, w) != (INPUT_SIZE, INPUT_SIZE):
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob


def unet_segment(image: WorkingImage, roi: np.ndarray, params: UNetParams) -> np.ndarray:
    """Boolean candidate mask from the U-Net (stage 4 for the AI algorithm)."""
    rgb, _ = model_input(image)
    mask = predict_probability(rgb, params.channel_order) > float(params.threshold)
    if params.restrict_to_brain:
        mask &= roi
    return mask
