"""Image validation, hashing, and RAM-safe loading for MIRROR."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from core.runtime import RuntimeProfile

SUPPORTED_FORMATS: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}

MAX_WORKING_DIMENSION = 1600
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB guard for 4 GB RAM systems


class ImageValidationError(ValueError):
    """Raised when an uploaded file is empty, oversized, corrupt, or unsupported."""


@dataclass(slots=True)
class LoadedImage:
    """Container holding original preserved bytes and a RAM-safe RGB working copy."""

    filename: str
    original_bytes: bytes
    sha256: str
    original_format: str
    mime_type: str
    file_size_bytes: int
    original_width: int
    original_height: int
    working_image: Image.Image
    working_rgb: np.ndarray
    downsampled: bool
    max_working_dim: int = MAX_WORKING_DIMENSION

    @property
    def working_width(self) -> int:
        return self.working_image.width

    @property
    def working_height(self) -> int:
        return self.working_image.height


def _read_bytes(source: bytes | bytearray | BinaryIO) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "seek"):
        source.seek(0)
    data = source.read()
    if not isinstance(data, (bytes, bytearray)):
        raise ImageValidationError("Input stream did not yield binary image data.")
    return bytes(data)


def load_image(
    source: bytes | bytearray | BinaryIO,
    filename: str = "uploaded_image",
    max_dimension: int | None = None,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
    profile: RuntimeProfile | None = None,
) -> LoadedImage:
    """Validate JPG/PNG/WEBP bytes, compute SHA-256, preserve bytes, and build a RAM-safe RGB copy."""
    effective_max_dim = (
        max_dimension
        if max_dimension is not None
        else (profile.max_working_dim if profile is not None else MAX_WORKING_DIMENSION)
    )
    raw_bytes = _read_bytes(source)
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ImageValidationError(f"File exceeds the {limit_mb:.0f} MB memory-safety limit.")

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

    # First pass: verify structural integrity without retaining decoded buffers.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            img_format = (probe.format or "").upper()
            if img_format not in SUPPORTED_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{img_format or 'UNKNOWN'}'. "
                    "Supported formats: JPEG, PNG, WEBP."
                )
            probe.verify()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc

    # Second pass: decode pixels and normalize orientation for the working copy.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as decoded:
            transposed = ImageOps.exif_transpose(decoded)
            orig_w, orig_h = transposed.size
            if orig_w <= 0 or orig_h <= 0:
                raise ImageValidationError("Image has non-positive dimensions.")

            # Flatten transparency onto neutral dark canvas before RGB conversion.
            if transposed.mode in ("RGBA", "LA") or (
                transposed.mode == "P" and "transparency" in transposed.info
            ):
                rgba = transposed.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (11, 13, 16))
                canvas.paste(rgba, mask=rgba.split()[3])
                rgb_image = canvas
            elif transposed.mode != "RGB":
                rgb_image = transposed.convert("RGB")
            else:
                rgb_image = transposed.copy()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Failed to decode image pixels: {exc}") from exc

    downsampled = max(orig_w, orig_h) > effective_max_dim
    if downsampled:
        scale = effective_max_dim / float(max(orig_w, orig_h))
        new_size = (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale))))
        working_image = rgb_image.resize(new_size, Image.Resampling.LANCZOS)
        rgb_image.close()
    else:
        working_image = rgb_image

    working_rgb = np.asarray(working_image, dtype=np.uint8)

    return LoadedImage(
        filename=filename or "uploaded_image",
        original_bytes=raw_bytes,
        sha256=sha256_hex,
        original_format=img_format,
        mime_type=SUPPORTED_FORMATS[img_format],
        file_size_bytes=len(raw_bytes),
        original_width=orig_w,
        original_height=orig_h,
        working_image=working_image,
        working_rgb=working_rgb,
        downsampled=downsampled,
        max_working_dim=effective_max_dim,
    )
