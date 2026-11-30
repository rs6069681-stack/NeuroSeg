"""
Input validation helpers.

These run before any decoding so that the user gets a clear message
(wrong extension, file too large, mismatched mask) instead of a stack trace.
"""

from __future__ import annotations

import numpy as np

import config
from core.errors import MaskShapeError, ParameterError, UnsupportedFormatError

# First bytes ("magic numbers") of each supported format.
_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "png": (b"\x89PNG\r\n\x1a\n",),
    "jpg": (b"\xff\xd8\xff",),
    "tiff": (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"),  # classic + BigTIFF
}
_GZIP_MAGIC = b"\x1f\x8b"


def detect_format(file_name: str) -> str:
    """Return the internal format name for a file name, or raise."""
    name = file_name.lower()
    # Check the longest extensions first so ".nii.gz" wins over ".gz".
    for ext in sorted(config.ALLOWED_EXTENSIONS, key=len, reverse=True):
        if name.endswith(ext):
            return config.ALLOWED_EXTENSIONS[ext]
    allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
    raise UnsupportedFormatError(
        f"'{file_name}' is not a supported file type. Supported types: {allowed}."
    )


def validate_upload(file_name: str, raw: bytes) -> str:
    """Check extension, size and file signature. Returns the format name."""
    fmt = detect_format(file_name)
    if not raw:
        raise UnsupportedFormatError(f"'{file_name}' is empty.")
    size_mb = len(raw) / (1024 * 1024)
    if size_mb > config.MAX_UPLOAD_MB:
        raise UnsupportedFormatError(
            f"'{file_name}' is {size_mb:.0f} MB; the limit is {config.MAX_UPLOAD_MB} MB."
        )
    if fmt in _SIGNATURES:
        if not any(raw.startswith(sig) for sig in _SIGNATURES[fmt]):
            raise UnsupportedFormatError(
                f"'{file_name}' has a .{fmt} extension but its contents are not a "
                f"{fmt.upper()} image. The file may be renamed or damaged."
            )
    elif fmt == "nifti" and file_name.lower().endswith(".gz"):
        if not raw.startswith(_GZIP_MAGIC):
            raise UnsupportedFormatError(
                f"'{file_name}' ends in .gz but is not a gzip-compressed file."
            )
    return fmt


def validate_odd(value: int, name: str, minimum: int = 3) -> int:
    """Kernel and block sizes must be odd integers of at least `minimum`."""
    value = int(value)
    if value < minimum or value % 2 == 0:
        raise ParameterError(f"{name} must be an odd number of at least {minimum} (got {value}).")
    return value


def validate_range(value: float, name: str, low: float, high: float) -> float:
    """Raise ParameterError if value is outside [low, high]."""
    if not (low <= value <= high):
        raise ParameterError(f"{name} must be between {low} and {high} (got {value}).")
    return value


def validate_mask_shape(mask: np.ndarray, shape: tuple[int, ...]) -> None:
    """Masks must match the image exactly; we never resize silently."""
    if mask.shape[:2] != tuple(shape[:2]):
        raise MaskShapeError(
            f"The mask is {mask.shape[1]}x{mask.shape[0]} pixels but the image is "
            f"{shape[1]}x{shape[0]}. Use the mask that belongs to this exact image."
        )
