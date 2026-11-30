"""
Exceptions raised by NeuroSeg.

Every message is written for the end user, so pages can show it directly
with st.error(...) without rewording.
"""


class NeuroSegError(Exception):
    """Base class for all expected, user-facing errors."""


class UnsupportedFormatError(NeuroSegError):
    """The file extension or content is not a supported image format."""


class CorruptFileError(NeuroSegError):
    """The file has a supported extension but could not be decoded."""


class EmptyImageError(NeuroSegError):
    """The image decoded but contains no usable signal (e.g. all one value)."""


class SliceRequiredError(NeuroSegError):
    """A 3D/4D volume was used without choosing a 2D slice first."""


class MaskShapeError(NeuroSegError):
    """A mask does not have the same height and width as the image."""


class BrainMaskError(NeuroSegError):
    """Brain extraction produced an implausible mask."""


class ParameterError(NeuroSegError):
    """A processing parameter is outside its valid range."""
