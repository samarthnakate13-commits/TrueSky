"""
FastAPI endpoint tests for TrueSky Phase 4.

Exercises every API endpoint using the synthetic FITS sky image via TestClient:
  GET /api/samples
  POST /api/process (synthetic FITS + invalid extension rejection)
  GET /api/status/{id}
  GET /api/result/{id}
  GET /api/jobs/{id}/images/{name}.png (all 6 images)
  POST /api/tamper/{id}
  GET /api/report/{id}
"""

from __future__ import annotations

from pathlib import Path
import time
import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from truesky.backend.app import PIPELINE_STEPS, REPO_ROOT, app
from truesky.backend.pipeline.stretch import to_uint8_rgb
from truesky.backend.tests.synthetic import generate_synthetic_sky, save_synthetic_fits


def test_samples_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/api/samples")
    assert resp.status_code == 200
    data = resp.json()
    ids = [s["id"] for s in data["samples"]]
    assert ids == ["m51", "lagoon"]
    for item in data["samples"]:
        assert "m51" in item["id"] or "lagoon" in item["id"]


def test_process_rejects_invalid_format(tmp_path: Path) -> None:
    client = TestClient(app)
    bad = tmp_path / "not_an_image.txt"
    bad.write_text("hello")
    with open(bad, "rb") as f:
        resp = client.post("/api/process", files={"file": ("not_an_image.txt", f, "text/plain")})
    assert resp.status_code == 400
    body = resp.json()
    assert "error" in body and isinstance(body["error"], str) and len(body["error"]) > 0
    assert "Unsupported file format" in body["error"]


def test_corrupt_png_upload_returns_clear_error_json(tmp_path: Path) -> None:
    client = TestClient(app)
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not valid png image bytes at all")
    with open(corrupt, "rb") as f:
        proc_resp = client.post("/api/process", files={"file": ("corrupt.png", f, "image/png")})
    assert proc_resp.status_code == 200
    job_id = proc_resp.json()["job_id"]

    deadline = time.time() + 20.0
    status_data = None
    while time.time() < deadline:
        status_data = client.get(f"/api/status/{job_id}").json()
        if status_data["done"]:
            break
        time.sleep(0.1)
    assert status_data is not None and status_data["done"] is True
    assert status_data["step"] == "Error"
    assert isinstance(status_data["error"], str) and "Could not decode" in status_data["error"]

    res_resp = client.get(f"/api/result/{job_id}")
    assert res_resp.status_code == 400
    assert "error" in res_resp.json()
    assert "Could not decode" in res_resp.json()["error"]


def _upload_and_wait_result(client: TestClient, file_path: Path, mime: str) -> dict:
    with open(file_path, "rb") as f:
        proc = client.post("/api/process", files={"file": (file_path.name, f, mime)})
    assert proc.status_code == 200
    job_id = proc.json()["job_id"]

    deadline = time.time() + 60.0
    status_data = None
    while time.time() < deadline:
        status_data = client.get(f"/api/status/{job_id}").json()
        if status_data["done"]:
            break
        time.sleep(0.2)
    assert status_data is not None and status_data["done"] is True
    assert status_data["error"] is None, f"Unexpected job error: {status_data['error']}"

    res_resp = client.get(f"/api/result/{job_id}")
    assert res_resp.status_code == 200
    payload = res_resp.json()
    assert payload["calibration"]["applied"] is False
    assert "stage2_truth_check" in payload and "score" in payload["stage2_truth_check"]
    assert set(payload["images"].keys()) == {"before", "after", "changemap", "staraudit", "removed", "background_model"}
    return payload


def test_user_uploads_8bit_png_jpeg_16bit_tiff_and_fits_without_calibration(tmp_path: Path) -> None:
    client = TestClient(app)

    # 1. Real 8-bit PNG (hubble_deep_field.png)
    hubble = REPO_ROOT / "sample_inputs" / "hubble_deep_field.png"
    res_png = _upload_and_wait_result(client, hubble, "image/png")
    assert res_png["is_8bit"] is True
    assert res_png["file_format"] == "PNG"
    assert res_png["stage2_truth_check"]["kept_count"] > 100

    # Generate small sky array for 8-bit JPEG, 16-bit TIFF, and uncalibrated FITS
    syn = generate_synthetic_sky(width=640, height=480, n_stars=80, n_hot_pixels=10, seed=7)
    img_lin = syn.image
    u8_rgb = to_uint8_rgb(np.clip(np.power(img_lin, 1.0 / 2.2), 0.0, 1.0))

    # 2. 8-bit JPEG upload
    jpg_path = tmp_path / "user_sky.jpg"
    Image.fromarray(u8_rgb).save(jpg_path, format="JPEG", quality=92)
    res_jpg = _upload_and_wait_result(client, jpg_path, "image/jpeg")
    assert res_jpg["is_8bit"] is True
    assert res_jpg["file_format"] == "JPG"

    # 3. 16-bit TIFF upload (OpenCV expects BGR uint16)
    tiff_path = tmp_path / "user_sky_16bit.tif"
    u16_bgr = cv2.cvtColor(np.clip(np.round(img_lin * 65535.0), 0, 65535).astype(np.uint16), cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(tiff_path), u16_bgr)
    res_tif = _upload_and_wait_result(client, tiff_path, "image/tiff")
    assert res_tif["is_8bit"] is False
    assert res_tif["file_format"] == "TIF"

    # 4. FITS without calibration
    fits_path = tmp_path / "user_sky_nocal.fits"
    save_synthetic_fits(fits_path, seed=7)
    res_fits = _upload_and_wait_result(client, fits_path, "application/fits")
    assert res_fits["is_8bit"] is False
    assert res_fits["file_format"] == "FITS"
    assert res_fits["calibration"]["status_label"] == "Calibration: skipped — no calibration frames provided"


def test_full_api_workflow_with_synthetic_fits(tmp_path: Path) -> None:
    client = TestClient(app)
    fits_path = tmp_path / "syn.fits"
    save_synthetic_fits(fits_path, seed=42)

    # 1. POST /api/process
    with open(fits_path, "rb") as f:
        proc_resp = client.post("/api/process", files={"file": ("syn.fits", f, "application/fits")})
    assert proc_resp.status_code == 200
    job_id = proc_resp.json()["job_id"]
    assert isinstance(job_id, str) and len(job_id) > 0

    # 2. Poll GET /api/status/{id}
    seen_steps = set()
    status_data = None
    deadline = time.time() + 60.0
    while time.time() < deadline:
        st = client.get(f"/api/status/{job_id}")
        assert st.status_code == 200
        status_data = st.json()
        assert status_data["steps"] == PIPELINE_STEPS
        seen_steps.add(status_data["step"])
        if status_data["done"]:
            break
        time.sleep(0.25)

    assert status_data is not None
    assert status_data["done"] is True
    assert status_data["error"] is None
    assert status_data["step"] == "Done"

    # 3. GET /api/result/{id}
    res_resp = client.get(f"/api/result/{job_id}")
    assert res_resp.status_code == 200
    result = res_resp.json()

    assert result["calibration"]["applied"] is False
    assert result["calibration"]["status_label"] == "Calibration: skipped — no calibration frames provided"
    assert result["stage1_calibration_audit"] is None

    s2 = result["stage2_truth_check"]
    assert s2["kept_count"] >= 285
    assert s2["invented_count"] == 0
    assert s2["score"]["score"] >= 90.0
    assert len(result["explanations"]) >= 5

    # Verify all 6 image URLs return valid PNG bytes
    expected_keys = {"before", "after", "changemap", "staraudit", "removed", "background_model"}
    assert set(result["images"].keys()) == expected_keys
    for key, url in result["images"].items():
        img_resp = client.get(url)
        assert img_resp.status_code == 200, f"Failed fetching {key}: {url}"
        assert img_resp.content[:4] == b"\x89PNG"

    # 4. POST /api/tamper/{id}
    tamper_resp = client.post(f"/api/tamper/{job_id}")
    assert tamper_resp.status_code == 200
    tamper = tamper_resp.json()
    assert tamper["passed"] is True
    assert tamper["fake_stars_caught"] == 5
    assert tamper["dimmed_stars_caught"] == 5

    # 5. GET /api/report/{id}
    rep_resp = client.get(f"/api/report/{job_id}")
    assert rep_resp.status_code == 200
    assert rep_resp.headers["content-type"].startswith("image/png")
    assert rep_resp.content[:4] == b"\x89PNG"
