"""
GraXpert AI background extraction wrapper for TrueSky.

Invokes the locally installed GraXpert CLI binary with its pinned AI
background-extraction neural model (CPU deterministic mode) to predict a smooth
2D/3D sky glow model. If GraXpert or its model file is missing or cannot run,
raises a clear error so TrueSky explicitly falls back to the classic method and
labels the result "Background: classic method (AI not available)".
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from astropy.io import fits

GRAXPERT_VERSION = "3.0.2"
GRAXPERT_MODEL_VERSION = "1.0.1"

_DEFAULT_BINARY_PATHS = (
    Path("/Applications/GraXpert.app/Contents/MacOS/GraXpert"),
    Path.home() / "Applications/GraXpert.app/Contents/MacOS/GraXpert",
)

_DEFAULT_MODEL_PATHS = (
    Path.home() / "Library/Application Support/GraXpert/bge-ai-models" / GRAXPERT_MODEL_VERSION / "model.onnx",
    Path.home() / ".local/share/GraXpert/bge-ai-models" / GRAXPERT_MODEL_VERSION / "model.onnx",
)


def _find_graxpert_binary() -> Path | None:
    """Locate the GraXpert executable, respecting TRUESKY_GRAXPERT_BIN override."""
    override = os.environ.get("TRUESKY_GRAXPERT_BIN")
    if override is not None:
        if not override.strip():
            return None
        p = Path(override)
        return p if p.is_file() and os.access(p, os.X_OK) else None

    for candidate in _DEFAULT_BINARY_PATHS:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    which_hit = shutil.which("GraXpert") or shutil.which("graxpert")
    if which_hit:
        p = Path(which_hit)
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def _find_graxpert_model() -> Path | None:
    """Locate the cached GraXpert AI BGE ONNX model, respecting TRUESKY_GRAXPERT_MODEL."""
    override = os.environ.get("TRUESKY_GRAXPERT_MODEL")
    if override is not None:
        if not override.strip():
            return None
        p = Path(override)
        return p if p.is_file() and os.access(p, os.R_OK) else None

    for candidate in _DEFAULT_MODEL_PATHS:
        try:
            if candidate.is_file() and os.access(candidate, os.R_OK):
                return candidate
        except OSError:
            continue
    return None


def is_graxpert_available() -> tuple[bool, str]:
    """Return (available, reason) describing whether GraXpert CLI and AI model are usable."""
    bin_path = _find_graxpert_binary()
    if bin_path is None:
        return False, "GraXpert CLI binary not found"
    model_path = _find_graxpert_model()
    if model_path is None:
        return False, f"GraXpert AI BGE model v{GRAXPERT_MODEL_VERSION} not found locally"
    return True, f"GraXpert {GRAXPERT_VERSION} (model {GRAXPERT_MODEL_VERSION}) ready"


def extract_ai_background_model(
    img: np.ndarray,
    smoothing: float = 0.0,
    timeout_s: int = 240,
) -> tuple[np.ndarray, str]:
    """
    Run GraXpert AI background extraction on a linear float32 image (2D or RGB)
    in deterministic CPU mode and return (bg_model, method_label).
    """
    available, reason = is_graxpert_available()
    if not available:
        raise RuntimeError(reason)

    bin_path = _find_graxpert_binary()
    assert bin_path is not None

    if img.ndim == 2:
        fits_data = np.ascontiguousarray(img, dtype=np.float32)
    elif img.ndim == 3 and img.shape[2] == 3:
        fits_data = np.ascontiguousarray(np.transpose(img, (2, 0, 1)), dtype=np.float32)
    else:
        raise ValueError(f"Expected 2D or 3-channel image for GraXpert, got shape {img.shape}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        in_fits = tmp_path / "input.fits"
        out_stem = tmp_path / "gx_out"
        fits.writeto(in_fits, fits_data, overwrite=True)

        env = os.environ.copy()
        cert_candidate = Path("/Applications/GraXpert.app/Contents/Resources/certifi/cacert.pem")
        if "SSL_CERT_FILE" not in env:
            if cert_candidate.is_file():
                env["SSL_CERT_FILE"] = str(cert_candidate)
            elif Path("/etc/ssl/cert.pem").is_file():
                env["SSL_CERT_FILE"] = "/etc/ssl/cert.pem"

        cmd = [
            str(bin_path),
            "-cli",
            "-cmd",
            "background-extraction",
            "-ai_version",
            GRAXPERT_MODEL_VERSION,
            "-correction",
            "Subtraction",
            "-smoothing",
            f"{float(smoothing):.2f}",
            "-gpu",
            "false",
            "-bg",
            "-output",
            str(out_stem),
            str(in_fits),
        ]

        proc = subprocess.run(
            cmd,
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-300:]
            raise RuntimeError(f"GraXpert exited with status {proc.returncode}: {tail}")

        bg_fits = tmp_path / "gx_out_background.fits"
        if not bg_fits.is_file():
            raise RuntimeError("GraXpert completed without writing *_background.fits model")

        raw_bg = fits.getdata(bg_fits)
        if raw_bg is None:
            raise RuntimeError("GraXpert background FITS contained no array data")

        bg_arr = np.asarray(raw_bg, dtype=np.float32)
        if img.ndim == 3 and bg_arr.ndim == 3 and bg_arr.shape[0] == 3:
            bg_arr = np.transpose(bg_arr, (1, 2, 0)).astype(np.float32)

        if bg_arr.shape != img.shape:
            raise RuntimeError(
                f"GraXpert background shape {bg_arr.shape} != input shape {img.shape}"
            )
        if not np.all(np.isfinite(bg_arr)):
            raise RuntimeError("GraXpert background model contains non-finite values")

        label = f"Background: AI (GraXpert {GRAXPERT_VERSION}, model {GRAXPERT_MODEL_VERSION})"
        return np.ascontiguousarray(bg_arr, dtype=np.float32), label
