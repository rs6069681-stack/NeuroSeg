"""
Shared test fixtures.

The images here are SYNTHETIC PHANTOMS built in code, so the true masks are
known exactly. They exist only to check that the code is correct; they are
never used as, or reported as, experimental results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make the project root importable when pytest is run from any folder.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_phantom(
    size: int = 256,
    noise: float = 0.03,
    seed: int = 0,
    lesion_value: float = 0.85,
    with_skull: bool = True,
) -> dict[str, np.ndarray]:
    """
    A head-like phantom:
        background 0 | skull ring 0.9 | dark gap 0.05 | brain 0.45 | lesion
    Returns the image (float32, 0..1) and the true lesion and brain masks.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    c = size / 2
    r = np.hypot(yy - c, xx - c)
    scale = size / 256

    img = np.zeros((size, size), dtype=np.float32)
    brain = r < 100 * scale
    if with_skull:
        img[(r >= 108 * scale) & (r < 118 * scale)] = 0.9
        img[(r >= 100 * scale) & (r < 108 * scale)] = 0.05
    img[brain] = 0.45

    # Elliptical lesion, off-centre.
    ly, lx, ay, ax = c - 30 * scale, c + 35 * scale, 18 * scale, 24 * scale
    lesion = ((yy - ly) / ay) ** 2 + ((xx - lx) / ax) ** 2 <= 1.0
    img[lesion] = lesion_value

    img += rng.normal(0, noise, img.shape).astype(np.float32)
    img[r >= 118 * scale] = 0.0 if with_skull else img[r >= 118 * scale]
    if not with_skull:
        img[~brain] = 0.0
    img = np.clip(img, 0, 1).astype(np.float32)
    return {"image": img, "lesion": lesion, "brain": brain}


@pytest.fixture
def phantom() -> dict[str, np.ndarray]:
    return make_phantom()


@pytest.fixture
def stripped_phantom() -> dict[str, np.ndarray]:
    """Phantom without a skull, like an already skull-stripped dataset."""
    return make_phantom(with_skull=False)


@pytest.fixture
def two_touching_discs() -> np.ndarray:
    """Two overlapping bright discs (radius 20, centres 36 px apart) on dark."""
    yy, xx = np.mgrid[:128, :128]
    a = np.hypot(yy - 64, xx - 46) < 20
    b = np.hypot(yy - 64, xx - 82) < 20
    img = np.full((128, 128), 0.2, dtype=np.float32)
    img[a | b] = 0.8
    return img
