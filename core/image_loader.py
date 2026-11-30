"""
Stage 1 - load and validate.

Turns the bytes of an uploaded file into an ImageSource, and then into the
single 2D WorkingImage that the rest of the pipeline uses. This is the only
module that knows about file formats.

Key rules:
* A 3D/4D volume is never treated as a 2D image: a slice must be chosen.
* Multichannel 2D files (e.g. the LGG dataset, which stores three MRI
  sequences as R, G, B) let the user pick one channel instead of averaging.
* Raw MRI intensities have no fixed unit, so they are clipped to the 1st-99th
  percentile of the non-zero pixels and scaled to [0, 1].
"""

from __future__ import annotations

import gzip
import hashlib

import cv2
import numpy as np

from core.errors import CorruptFileError, EmptyImageError, SliceRequiredError, UnsupportedFormatError
from core.models import ImageSource, SliceSelection, WorkingImage
from utils.validation import validate_mask_shape, validate_upload

AXIS_NAMES = {0: "sagittal", 1: "coronal", 2: "axial"}


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------
def load_source(file_name: str, raw: bytes) -> ImageSource:
    """Validate and decode an uploaded file into an ImageSource."""
    fmt = validate_upload(file_name, raw)
    file_hash = hashlib.sha256(raw).hexdigest()

    if fmt == "nifti":
        data, spacing = _decode_nifti(file_name, raw)
        is_volume = data.ndim >= 3
        return ImageSource(file_name, file_hash, fmt, data, is_volume, 1, spacing)

    data, is_volume = _decode_2d(file_name, raw)
    channels = 1 if (data.ndim == 2 or is_volume) else data.shape[2]
    return ImageSource(file_name, file_hash, fmt, data, is_volume, channels, None)


def _decode_2d(file_name: str, raw: bytes) -> tuple[np.ndarray, bool]:
    """Decode PNG / JPG / TIFF with OpenCV. Multi-page TIFFs become volumes."""
    buf = np.frombuffer(raw, dtype=np.uint8)

    # A multi-page TIFF is a stack of slices, so it is handled as a volume.
    pages: list[np.ndarray] = []
    try:
        ok, pages = cv2.imdecodemulti(buf, cv2.IMREAD_UNCHANGED)
        if not ok:
            pages = []
    except cv2.error:
        pages = []
    if len(pages) > 1:
        first = pages[0]
        if all(p.shape == first.shape and p.ndim == 2 for p in pages):
            return np.stack(pages, axis=2), True
        raise UnsupportedFormatError(
            f"'{file_name}' contains {len(pages)} pages of different sizes or colour pages. "
            "Only multi-page TIFFs of same-sized grayscale slices are supported."
        )

    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise CorruptFileError(f"'{file_name}' could not be decoded. The file may be damaged.")

    if img.ndim == 3:
        if img.shape[2] == 4:  # drop alpha channel
            img = img[:, :, :3]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # OpenCV decodes as BGR
        # MRI exported as colour often has three identical channels: treat as gray.
        if np.array_equal(img[:, :, 0], img[:, :, 1]) and np.array_equal(img[:, :, 1], img[:, :, 2]):
            img = img[:, :, 0]
    if img.size == 0:
        raise EmptyImageError(f"'{file_name}' contains no pixels.")
    return img, False


def _decode_nifti(file_name: str, raw: bytes) -> tuple[np.ndarray, tuple[float, ...]]:
    """
    Decode a .nii / .nii.gz file with NiBabel, entirely in memory.

    No temporary file is used: on Windows a temporary file that NiBabel still
    has open cannot be deleted, so files would pile up in the temp folder.
    """
    import nibabel as nib  # imported here so 2D-only use does not need it loaded

    try:
        data_bytes = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    except (OSError, EOFError) as exc:
        raise CorruptFileError(f"'{file_name}' is not a valid gzip-compressed NIfTI file.") from exc
    nii = None
    for cls in (nib.Nifti1Image, nib.Nifti2Image):  # header size tells them apart
        try:
            nii = cls.from_bytes(data_bytes)
            break
        except Exception:  # nibabel raises several different types
            continue
    if nii is None:
        raise CorruptFileError(f"'{file_name}' is not a readable NIfTI-1 or NIfTI-2 file.")
    try:
        data = np.asarray(nii.get_fdata(dtype=np.float32), dtype=np.float32).copy()  # private copy
    except Exception as exc:
        raise CorruptFileError(f"'{file_name}' has a NIfTI header but its image data could not be read ({exc}).") from exc
    zooms = tuple(float(z) for z in nii.header.get_zooms())

    # Drop singleton dimensions beyond the third, e.g. (240, 240, 155, 1).
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim == 3 and data.shape[2] == 1:
        data = data[:, :, 0]
    if data.ndim not in (2, 3, 4):
        raise UnsupportedFormatError(
            f"'{file_name}' has {data.ndim} dimensions; only 2D, 3D and 4D NIfTI files are supported."
        )
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return data, zooms[:3]


# ---------------------------------------------------------------------------
# Describing and slicing
# ---------------------------------------------------------------------------
def volume_shape(src: ImageSource) -> dict:
    """Information the UI needs to build slice / channel selectors."""
    info: dict = {
        "is_volume": src.is_volume,
        "shape": tuple(int(s) for s in src.data.shape),
        "channels": src.channels,
        "volumes": 1,
        "slices_per_axis": None,
        "orient_nifti": src.file_format == "nifti",
    }
    if src.is_volume:
        if src.file_format == "nifti":
            info["slices_per_axis"] = {a: int(src.data.shape[a]) for a in range(3)}
            if src.data.ndim == 4:
                info["volumes"] = int(src.data.shape[3])
        else:  # multi-page TIFF: pages are along axis 2 only
            info["slices_per_axis"] = {2: int(src.data.shape[2])}
    return info


def _select_2d(src: ImageSource, sel: SliceSelection) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Return the raw 2D array chosen by `sel`, plus its (row, col) spacing."""
    data = src.data
    if not src.is_volume:
        if data.ndim == 3:  # colour / multichannel 2D image
            if sel.channel is None:
                if data.dtype == np.uint8 or data.dtype == np.uint16:
                    return cv2.cvtColor(data, cv2.COLOR_RGB2GRAY), None
                return data.astype(np.float32).mean(axis=2), None
            if not 0 <= sel.channel < data.shape[2]:
                raise SliceRequiredError(
                    f"Channel {sel.channel} does not exist; this image has {data.shape[2]} channels."
                )
            return data[:, :, sel.channel], None
        return data, None

    # ----- volumes -----
    if sel.axis is None or sel.index is None:
        raise SliceRequiredError(
            f"'{src.file_name}' is a 3D volume of shape {data.shape}. "
            "Choose an axis and slice before processing."
        )
    if src.file_format != "nifti" and sel.axis != 2:
        raise SliceRequiredError("Multi-page TIFF stacks can only be sliced along their page axis.")
    if data.ndim == 4:
        if sel.volume_index is None:
            raise SliceRequiredError(
                f"'{src.file_name}' is a 4D file with {data.shape[3]} volumes. Choose a volume first."
            )
        if not 0 <= sel.volume_index < data.shape[3]:
            raise SliceRequiredError(f"Volume index must be between 0 and {data.shape[3] - 1}.")
        data = data[..., sel.volume_index]
    if sel.axis not in (0, 1, 2):
        raise SliceRequiredError("Axis must be 0 (sagittal), 1 (coronal) or 2 (axial).")
    n = data.shape[sel.axis]
    if not 0 <= sel.index < n:
        raise SliceRequiredError(f"Slice index must be between 0 and {n - 1} for this axis.")

    slice_2d = np.take(data, sel.index, axis=sel.axis)
    spacing = None
    if src.file_format == "nifti":
        # NIfTI stores (x, y, z); rotating by 90 degrees gives the usual
        # radiological display with anterior at the top.
        slice_2d = np.rot90(slice_2d)
        remaining = [a for a in range(3) if a != sel.axis]  # [a, b] before rotation
        if src.spacing_mm is not None and len(src.spacing_mm) >= 3:
            # After rot90 the rows run along axis b and the columns along axis a.
            spacing = (src.spacing_mm[remaining[1]], src.spacing_mm[remaining[0]])
    return np.ascontiguousarray(slice_2d), spacing


def normalize_intensity(arr: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """
    Scale an array to float32 in [0, 1].

    8-bit images are already display-scaled, so they are divided by 255.
    Anything else (16-bit, float NIfTI) is clipped to the low/high percentile
    of its non-zero pixels first, because raw MRI values have no fixed unit and
    a few extreme voxels would otherwise squash all contrast.
    """
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    a = arr.astype(np.float32)
    nonzero = a[a != 0]
    sample = nonzero if nonzero.size > 0 else a.ravel()
    lo, hi = np.percentile(sample, [low_pct, high_pct])
    if hi <= lo:
        lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros_like(a, dtype=np.float32)
    lo = min(lo, 0.0) if a.min() >= 0 else lo  # keep true background at 0
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def extract_slice(src: ImageSource, sel: SliceSelection | None = None) -> WorkingImage:
    """Produce the 2D working image (float32, 0..1) for a source and selection."""
    sel = sel or SliceSelection()
    raw2d, spacing = _select_2d(src, sel)
    if raw2d.ndim != 2:
        raise SliceRequiredError("The selection did not produce a 2D image.")
    if raw2d.min() == raw2d.max():
        raise EmptyImageError(
            "The selected image or slice has the same value everywhere, so there is nothing to segment."
        )
    pixels = normalize_intensity(raw2d)
    return WorkingImage(pixels=pixels, source=src, selection=sel, pixel_spacing_mm=spacing)


def load_ground_truth(
    file_name: str, raw: bytes, sel: SliceSelection, shape: tuple[int, int]
) -> np.ndarray:
    """
    Load a ground-truth mask with the same slice choice as the image.

    Any non-zero pixel counts as foreground. For colour masks a pixel is
    foreground if any channel is non-zero. The mask must match `shape` exactly.
    """
    src = load_source(file_name, raw)
    if src.is_volume:
        mask_sel = SliceSelection(axis=sel.axis, index=sel.index, volume_index=None)
        if src.data.ndim == 4:
            mask_sel = sel
        mask2d, _ = _select_2d(src, mask_sel)
    else:
        mask2d = src.data if src.data.ndim == 2 else src.data.max(axis=2)
    mask = np.asarray(mask2d) > 0
    validate_mask_shape(mask, shape)
    return mask
