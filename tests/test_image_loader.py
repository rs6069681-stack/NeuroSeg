"""Tests for core/image_loader.py and utils/validation.py."""

from __future__ import annotations

import gzip
import io

import cv2
import nibabel as nib
import numpy as np
import pytest

from core.errors import (
    CorruptFileError,
    EmptyImageError,
    MaskShapeError,
    SliceRequiredError,
    UnsupportedFormatError,
)
from core.image_loader import extract_slice, load_ground_truth, load_source, volume_shape
from core.models import SliceSelection


def _encode(img: np.ndarray, ext: str) -> bytes:
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


def _nifti_bytes(vol: np.ndarray, zooms=(1.0, 1.0, 1.0), gz: bool = True) -> bytes:
    nii = nib.Nifti1Image(vol, affine=np.eye(4))
    nii.header.set_zooms((tuple(zooms) + (1.0,) * 4)[: vol.ndim])
    raw = nii.to_bytes()
    return gzip.compress(raw) if gz else raw


@pytest.mark.parametrize("ext,name", [(".png", "a.png"), (".jpg", "a.jpg"), (".tif", "a.tif")])
def test_2d_formats_load_as_float_0_1(ext, name):
    img = np.tile(np.arange(64, dtype=np.uint8) * 4, (32, 1))
    src = load_source(name, _encode(img, ext))
    assert not src.is_volume and src.channels == 1
    wi = extract_slice(src)
    assert wi.pixels.dtype == np.float32
    assert wi.shape == (32, 64)
    assert 0.0 <= wi.pixels.min() and wi.pixels.max() <= 1.0
    assert wi.pixel_spacing_mm is None  # PNG/JPG/TIFF carry no physical size


def test_gray_stored_as_rgb_becomes_single_channel():
    g = np.random.default_rng(0).integers(0, 255, (20, 20), dtype=np.uint8)
    src = load_source("g.png", _encode(np.dstack([g, g, g]), ".png"))
    assert src.channels == 1 and src.data.ndim == 2


def test_multichannel_tiff_channel_selection_uses_rgb_order():
    r = np.full((10, 10), 10, np.uint8)
    g = np.full((10, 10), 200, np.uint8)
    b = np.full((10, 10), 90, np.uint8)
    g[0, 0] = 0  # avoid a constant image
    bgr = np.dstack([b, g, r])  # OpenCV writes BGR
    src = load_source("lgg.tif", _encode(bgr, ".tif"))
    assert src.channels == 3
    chosen = src.data[:, :, 1]  # channel 1 = green after RGB conversion
    assert chosen[5, 5] == 200
    wi = extract_slice(src, SliceSelection(channel=1))
    assert wi.pixels[5, 5] == pytest.approx(200 / 255)


def test_nifti_volume_requires_slice_and_reports_spacing():
    vol = np.zeros((40, 50, 30), dtype=np.float32)
    vol[10:30, 10:40, 10:20] = 100.0
    src = load_source("brain.nii.gz", _nifti_bytes(vol, (1.0, 2.0, 3.0)))
    assert src.is_volume
    info = volume_shape(src)
    assert info["slices_per_axis"] == {0: 40, 1: 50, 2: 30}
    with pytest.raises(SliceRequiredError):
        extract_slice(src)  # a 3D volume is never treated as a 2D image
    wi = extract_slice(src, SliceSelection(axis=2, index=15))
    # rot90 of an (x=40, y=50) slice -> rows follow y, columns follow x.
    assert wi.shape == (50, 40)
    assert wi.pixel_spacing_mm == (2.0, 1.0)


def test_uncompressed_nifti_and_4d_volume_index():
    vol = np.random.default_rng(1).random((16, 16, 8, 3)).astype(np.float32)
    src = load_source("v.nii", _nifti_bytes(vol, gz=False))
    assert volume_shape(src)["volumes"] == 3
    with pytest.raises(SliceRequiredError):
        extract_slice(src, SliceSelection(axis=2, index=2))
    wi = extract_slice(src, SliceSelection(axis=2, index=2, volume_index=1))
    assert wi.shape == (16, 16)


def test_slice_index_out_of_range():
    vol = np.random.default_rng(2).random((8, 8, 4)).astype(np.float32)
    src = load_source("v.nii.gz", _nifti_bytes(vol))
    with pytest.raises(SliceRequiredError):
        extract_slice(src, SliceSelection(axis=2, index=4))


def test_unsupported_extension():
    with pytest.raises(UnsupportedFormatError):
        load_source("scan.bmp", b"BM....")


def test_renamed_file_is_rejected_by_signature():
    with pytest.raises(UnsupportedFormatError):
        load_source("fake.png", b"this is not a png file")


def test_corrupt_png_body():
    good = _encode(np.zeros((10, 10), np.uint8) + 5, ".png")
    with pytest.raises(CorruptFileError):
        load_source("broken.png", good[:20])


def test_corrupt_nifti():
    with pytest.raises(CorruptFileError):
        load_source("bad.nii.gz", gzip.compress(b"not a nifti header"))


def test_constant_image_is_rejected():
    src = load_source("flat.png", _encode(np.full((10, 10), 7, np.uint8), ".png"))
    with pytest.raises(EmptyImageError):
        extract_slice(src)


def test_ground_truth_binarised_and_shape_checked():
    mask = np.zeros((20, 30), np.uint8)
    mask[5:10, 5:10] = 255
    m = load_ground_truth("m.png", _encode(mask, ".png"), SliceSelection(), (20, 30))
    assert m.dtype == bool and m.sum() == 25
    with pytest.raises(MaskShapeError):
        load_ground_truth("m.png", _encode(mask, ".png"), SliceSelection(), (30, 30))
