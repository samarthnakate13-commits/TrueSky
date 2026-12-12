"""
Image loader for TrueSky.

Reads FITS, DSLR RAW, or standard images (JPEG, PNG, TIFF) and converts them
into a linear float32 numpy array scaled to 0..1. Keeps the original array
read-only so no cleaning step can ever alter the reference data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps


FITS_EXTENSIONS = {".fits", ".fit", ".fts"}
RAW_EXTENSIONS = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef"}
STANDARD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class LoadedImage:
    """Container for the read-only original image and metadata."""

    original: np.ndarray          # Read-only float32 array in [0, 1], shape (H, W) or (H, W, 3)
    working_copy: np.ndarray      # Downscaled copy (<= 2400 px) if longest side > 4000, else same ref
    is_color: bool
    file_format: str
    width: int
    height: int
    was_downscaled_preview: bool
    is_8bit: bool = False
    used_full_res_checks: bool = True
    raw_bayer: np.ndarray | None = None
    bayer_pattern: str | None = None
    exposure_s: float | None = None


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    """Convert sRGB-encoded values in [0, 1] to linear light values in [0, 1]."""
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
    return np.where(
        arr <= 0.04045,
        arr / 12.92,
        np.power((arr + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    """Convert linear light values in [0, 1] to sRGB-encoded values in [0, 1]."""
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
    return np.where(
        arr <= 0.0031308,
        arr * 12.92,
        1.055 * np.power(arr, 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def to_luminance(img: np.ndarray) -> np.ndarray:
    """Return single-channel float32 luminance (mean of R, G, B for colour images)."""
    if img.ndim == 2:
        return img.astype(np.float32, copy=False)
    if img.ndim == 3:
        return np.mean(img[:, :, :3], axis=2, dtype=np.float32)
    raise ValueError(f"Expected 2D or 3D image array, got shape {img.shape}")


def _normalize_fits_array(data: np.ndarray) -> np.ndarray:
    """Normalize a FITS numeric array into linear float32 [0, 1]."""
    arr = np.asarray(data)

    # Handle 3D FITS cubes stored as (C, H, W) vs (H, W, C)
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[1] > 4 and arr.shape[2] > 4:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
    elif arr.ndim > 3:
        arr = np.squeeze(arr)
        if arr.ndim > 3:
            raise ValueError(f"Unsupported FITS dimensionality: {arr.shape}")

    if np.issubdtype(arr.dtype, np.unsignedinteger):
        max_val = float(np.iinfo(arr.dtype).max)
        out = arr.astype(np.float32) / max_val
    elif np.issubdtype(arr.dtype, np.signedinteger):
        arr_f = arr.astype(np.float32)
        dmin = float(np.nanmin(arr_f))
        dmax = float(np.nanmax(arr_f))
        if dmin >= 0.0 and dmax <= 65535.0 and arr.dtype == np.int16:
            out = arr_f / 65535.0
        elif dmax > dmin:
            out = (arr_f - dmin) / (dmax - dmin)
        else:
            out = np.zeros_like(arr_f, dtype=np.float32)
    else:
        arr_f = arr.astype(np.float32)
        finite_mask = np.isfinite(arr_f)
        if not np.all(finite_mask):
            fill_val = float(np.nanmedian(arr_f)) if np.any(finite_mask) else 0.0
            arr_f = np.where(finite_mask, arr_f, fill_val)
        dmin = float(np.min(arr_f))
        dmax = float(np.max(arr_f))
        if dmin >= 0.0 and dmax <= 1.0:
            out = arr_f
        elif dmin >= 0.0 and dmax <= 65535.0 and dmax > 255.0:
            out = arr_f / 65535.0
        elif dmax > dmin:
            out = (arr_f - dmin) / (dmax - dmin)
        else:
            out = np.zeros_like(arr_f, dtype=np.float32)

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def debayer_array(arr: np.ndarray, bayer_pattern: str) -> np.ndarray:
    """Debayer a 2D float32 Bayer mosaic image [0, 1] into 3-channel float32 RGB [0, 1]."""
    bayer = bayer_pattern.strip().upper()
    bayer_map = {
        "RGGB": cv2.COLOR_BayerBG2RGB,
        "BGGR": cv2.COLOR_BayerRG2RGB,
        "GRBG": cv2.COLOR_BayerGB2RGB,
        "GBRG": cv2.COLOR_BayerGR2RGB,
    }
    code = bayer_map.get(bayer)
    if code is None:
        return arr
    scaled_u16 = np.clip(np.round(arr * 65535.0), 0, 65535).astype(np.uint16)
    rgb_u16 = cv2.cvtColor(scaled_u16, code)
    return (rgb_u16.astype(np.float32) / 65535.0).astype(np.float32)


def _load_fits(path: Path) -> tuple[np.ndarray, np.ndarray | None, str | None, float | None]:
    """Read the first valid image HDU from a FITS file, debayering if BAYERPAT is set."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim >= 2:
                norm = _normalize_fits_array(hdu.data)
                exp_raw = hdu.header.get("EXPTIME", hdu.header.get("EXPOSURE"))
                exposure_s = float(exp_raw) if exp_raw is not None else None
                bayer = str(hdu.header.get("BAYERPAT", "")).strip().upper()
                if norm.ndim == 2 and bayer in {"RGGB", "BGGR", "GRBG", "GBRG"}:
                    debayered = debayer_array(norm, bayer)
                    return debayered, norm, bayer, exposure_s
                return norm, None, None, exposure_s
    raise ValueError(f"No 2D/3D image data found in FITS file: {path.name}")


def _load_raw(path: Path) -> np.ndarray:
    """Read a DSLR RAW image linearly with gamma=(1, 1) and no auto-brightening."""
    import rawpy

    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
        )
    return np.clip(rgb.astype(np.float32) / 65535.0, 0.0, 1.0)


def _load_standard_image(path: Path) -> tuple[np.ndarray, bool]:
    """Read JPEG, PNG, or TIFF into linear float32 [0, 1] and report if source was 8-bit."""
    suffix = path.suffix.lower()

    # Use OpenCV IMREAD_UNCHANGED for 16-bit PNG/TIFF preservation
    if suffix in {".tif", ".tiff", ".png"}:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Could not decode image file: {path.name}")
        if raw.ndim == 3:
            if raw.shape[2] == 4:
                raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
            elif raw.shape[2] == 3:
                raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            elif raw.shape[2] == 1:
                raw = raw[:, :, 0]
        if raw.dtype == np.uint16:
            # 16-bit PNG/TIFF astrophotography files are typically linear
            return np.clip(raw.astype(np.float32) / 65535.0, 0.0, 1.0), False
        if raw.dtype == np.uint8:
            # 8-bit PNG/TIFF are typically sRGB gamma-encoded
            return srgb_to_linear(raw.astype(np.float32) / 255.0), True
        arr_f = raw.astype(np.float32)
        dmin, dmax = float(np.min(arr_f)), float(np.max(arr_f))
        if dmin >= 0.0 and dmax <= 1.0:
            return arr_f, False
        if dmax > dmin:
            return np.clip((arr_f - dmin) / (dmax - dmin), 0.0, 1.0).astype(np.float32), False
        return np.zeros_like(arr_f, dtype=np.float32), False

    # JPEG / WebP / BMP: handle EXIF orientation cleanly via Pillow
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGB")
        elif img.mode == "L":
            pass
        elif img.mode != "RGB":
            img = img.convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return srgb_to_linear(arr), True


def load_image(path: str | Path, preview_max_side: int = 2400) -> LoadedImage:
    """
    Load an astronomical or standard sky image into a read-only linear float32 array [0, 1].

    If the longest side exceeds 4000 px, also builds a downscaled working copy
    for web preview and optional fast-path fallback.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    ext = file_path.suffix.lower()
    is_8bit = False
    raw_bayer: np.ndarray | None = None
    bayer_pattern: str | None = None
    exposure_s: float | None = None
    if ext in FITS_EXTENSIONS:
        arr, raw_bayer, bayer_pattern, exposure_s = _load_fits(file_path)
        file_format = "FITS"
    elif ext in RAW_EXTENSIONS:
        arr = _load_raw(file_path)
        file_format = f"RAW ({ext.lstrip('.').upper()})"
    elif ext in STANDARD_EXTENSIONS:
        arr, is_8bit = _load_standard_image(file_path)
        file_format = ext.lstrip(".").upper()
    else:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported: FITS, RAW (.cr2/.cr3/.nef/.arw/.dng), JPEG, PNG, TIFF."
        )

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.setflags(write=False)

    if raw_bayer is not None:
        raw_bayer = np.ascontiguousarray(raw_bayer, dtype=np.float32)
        raw_bayer.setflags(write=False)

    height, width = arr.shape[:2]
    is_color = arr.ndim == 3 and arr.shape[2] == 3
    longest = max(height, width)

    if longest > 4000:
        scale = preview_max_side / float(longest)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        working = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        working = np.clip(working, 0.0, 1.0).astype(np.float32)
        working.setflags(write=False)
        was_downscaled = True
    else:
        working = arr
        was_downscaled = False

    return LoadedImage(
        original=arr,
        working_copy=working,
        is_color=is_color,
        file_format=file_format,
        width=width,
        height=height,
        was_downscaled_preview=was_downscaled,
        is_8bit=is_8bit,
        used_full_res_checks=True,
        raw_bayer=raw_bayer,
        bayer_pattern=bayer_pattern,
        exposure_s=exposure_s,
    )
