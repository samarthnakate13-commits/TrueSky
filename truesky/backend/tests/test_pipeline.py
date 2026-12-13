"""
End-to-end automated tests for TrueSky Phase 1 cleaning and Phase 2 Truth Check.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from truesky.backend.pipeline.loader import load_image
from truesky.backend.pipeline.runner import run_cleaning_pipeline
from truesky.backend.truthcheck.runner import run_truth_check
from truesky.backend.truthcheck.tamper import run_tamper_test
from truesky.backend.explain import build_explanations
from truesky.backend.tests.synthetic import generate_synthetic_sky, save_synthetic_fits


def test_loader_preserves_readonly_original(tmp_path: Path) -> None:
    fits_path = tmp_path / "syn.fits"
    save_synthetic_fits(fits_path, seed=42)
    loaded = load_image(fits_path)
    assert loaded.original.flags.writeable is False
    assert loaded.original.dtype == np.float32
    assert float(loaded.original.min()) >= 0.0
    assert float(loaded.original.max()) <= 1.0


def test_synthetic_cleaning_truth_check_and_tamper(tmp_path: Path) -> None:
    fits_path = tmp_path / "syn.fits"
    _, truth = save_synthetic_fits(fits_path, seed=42)

    cleaning = run_cleaning_pipeline(fits_path, use_graxpert=False)
    # Original array remains untouched and read-only
    assert cleaning.loaded.original.flags.writeable is False

    # Hot pixels & trails
    hp_tp = int(np.count_nonzero(cleaning.hot_pixels.mask & truth.hot_pixel_mask))
    assert hp_tp >= 48
    assert cleaning.trails.count == 2
    assert cleaning.trails.fill_diff_sigma is not None
    assert cleaning.trails.fill_diff_sigma < 0.5
    assert cleaning.background.unevenness_after < cleaning.background.unevenness_before * 0.25
    assert cleaning.denoise.sigma_after < cleaning.denoise.sigma_before

    # Truth Check
    tc = run_truth_check(cleaning)
    after_xy = np.column_stack([tc.after_stars.x, tc.after_stars.y])
    dists_gt, _ = cKDTree(after_xy).query(truth.star_xy, k=1)
    recovered = int(np.count_nonzero(dists_gt <= 2.0))
    assert recovered / len(truth.star_xy) >= 0.95
    assert tc.residual.removed_star_count == 0
    assert tc.residual.extended_signal_count == 0

    # Tamper test: must catch 5/5 fake stars and 5/5 dimmed stars
    tamper = run_tamper_test(
        cleaned_linear=cleaning.denoise.image,
        before_stars=tc.before_stars,
        after_stars=tc.after_stars,
        pedestal=cleaning.background.pedestal,
        trail_mask=cleaning.trails.mask,
        seed=12345,
    )
    assert tamper.passed is True
    assert tamper.fake_stars_caught == 5
    assert tamper.dimmed_stars_caught == 5


def test_deterministic_outputs(tmp_path: Path) -> None:
    fits_path = tmp_path / "syn.fits"
    save_synthetic_fits(fits_path, seed=42)

    c1 = run_cleaning_pipeline(fits_path, use_graxpert=False)
    t1 = run_truth_check(c1)
    c2 = run_cleaning_pipeline(fits_path, use_graxpert=False)
    t2 = run_truth_check(c2)

    assert t1.audit.kept_count == t2.audit.kept_count
    assert t1.audit.removed_count == t2.audit.removed_count
    assert t1.audit.invented_count == t2.audit.invented_count
    assert t1.score.score == t2.score.score


def test_explanations_word_limit_and_numbers(tmp_path: Path) -> None:
    fits_path = tmp_path / "syn.fits"
    save_synthetic_fits(fits_path, seed=42)
    cleaning = run_cleaning_pipeline(fits_path, use_graxpert=False)
    truth = run_truth_check(cleaning)
    cards = build_explanations(cleaning, truth)

    assert len(cards) >= 5
    for card in cards:
        for sentence in card.sentences:
            assert len(sentence.split()) <= 25


def test_before_and_after_use_identical_background_method_and_box(tmp_path: Path) -> None:
    fits_path = tmp_path / "syn.fits"
    save_synthetic_fits(fits_path, seed=42)
    cleaning = run_cleaning_pipeline(fits_path, use_graxpert=False)
    truth = run_truth_check(cleaning)

    assert truth.calibration_audit is None
    assert truth.before_stars.bg_method == truth.after_stars.bg_method
    assert truth.before_stars.bg_box_size == truth.after_stars.bg_box_size


def test_extended_signal_caps_truth_label_and_trail_explanation(tmp_path: Path) -> None:
    from truesky.backend.truthcheck.residual import ExtendedRemovedRegion, ResidualResult
    from truesky.backend.truthcheck.score import compute_truth_score

    fits_path = tmp_path / "syn.fits"
    save_synthetic_fits(fits_path, seed=42)
    cleaning = run_cleaning_pipeline(fits_path, use_graxpert=False)
    truth = run_truth_check(cleaning)

    # Synthetic has trails: check requested trail wording
    trail_card = next(c for c in build_explanations(cleaning, truth) if c.id == "trails")
    joined = " ".join(trail_card.sentences)
    assert "We filled the trail with noise matched to the surrounding sky." in joined
    assert "Yellow areas are estimates, not real data." in joined

    # Extended signal caps label at "Check flagged areas" regardless of high star score
    dummy_res = ResidualResult(
        residual_map=truth.residual.residual_map,
        removed_sources=[],
        removed_star_count=0,
        smooth_fraction=truth.residual.smooth_fraction,
        noise_fraction=truth.residual.noise_fraction,
        structured_fraction=0.0,
        extended_signal_regions=[ExtendedRemovedRegion(x=1154.3, y=2216.3, area_px=287399, peak_sigma=3.82)],
        extended_signal_count=1,
    )
    score_res = compute_truth_score(truth.audit, dummy_res)
    assert score_res.score >= 95.0
    assert score_res.label == "Check flagged areas"


def test_even_sky_explanation_and_absolute_changemap_alpha() -> None:
    from truesky.backend.truthcheck.changemap import render_change_map

    h, w = 64, 64
    after_u8 = np.full((h, w, 3), 20, dtype=np.uint8)
    # Nearly flat sky glow: peak excess = 0.0005, background sigma = 0.001
    # alpha = clip(0.0005 / (5 * 0.001), 0, 0.4) = 0.10 max (not 0.40!)
    bg_lum = np.full((h, w), 0.05, dtype=np.float32)
    bg_lum[:, 32:] = 0.0505
    trail_mask = np.zeros((h, w), dtype=bool)
    hp_mask = np.zeros((h, w), dtype=bool)
    dn_delta = np.zeros((h, w), dtype=np.float32)

    cm = render_change_map(
        after_stretched_u8=after_u8,
        bg_model_lum=bg_lum,
        pedestal=0.05,
        trail_mask=trail_mask,
        hot_pixel_mask=hp_mask,
        denoise_delta_lum=dn_delta,
        bg_sigma=0.001,
    )
    # Blue excess on flat left half is 0 -> exact grey 20; right half alpha=0.10 -> blue channel < 60
    assert int(cm[10, 10, 2]) == 20
    assert 35 <= int(cm[10, 50, 2]) <= 55


def test_raw_bayer_hot_pixels_removed_before_debayer_no_blobs(tmp_path: Path) -> None:
    from astropy.io import fits
    from truesky.backend.pipeline.hot_pixels import remove_hot_pixels_bayer
    from truesky.backend.pipeline.loader import debayer_array
    from truesky.backend.truthcheck.stars import detect_stars

    h, w = 800, 1000
    rng = np.random.default_rng(77)
    raw = np.full((h, w), 0.05, dtype=np.float32)
    raw += rng.normal(0.0, 0.004, size=(h, w)).astype(np.float32)

    # Plant 40 real Gaussian stars (sigma >= 2.2 px -> large multi-pixel blobs)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    star_xy = []
    for _ in range(40):
        sx = float(rng.uniform(50, w - 50))
        sy = float(rng.uniform(50, h - 50))
        sig = float(rng.uniform(2.3, 3.0))
        amp = float(rng.uniform(0.15, 0.45))
        x0, x1 = max(0, int(sx - 12)), min(w, int(sx + 13))
        y0, y1 = max(0, int(sy - 12)), min(h, int(sy + 13))
        r2 = (xx[y0:y1, x0:x1] - sx) ** 2 + (yy[y0:y1, x0:x1] - sy) ** 2
        raw[y0:y1, x0:x1] += amp * np.exp(-0.5 * r2 / (sig * sig))
        star_xy.append([sx, sy])

    # Plant 50 isolated single-pixel Bayer hot pixels well away from stars
    star_arr = np.array(star_xy, dtype=np.float32)
    hp_coords = []
    while len(hp_coords) < 50:
        hx = int(rng.integers(20, w - 20))
        hy = int(rng.integers(20, h - 20))
        if np.min(np.hypot(star_arr[:, 0] - hx, star_arr[:, 1] - hy)) < 25.0:
            continue
        if any(abs(px - hx) < 6 and abs(py - hy) < 6 for px, py in hp_coords):
            continue
        raw[hy, hx] += float(rng.uniform(0.35, 0.75))
        hp_coords.append((hx, hy))

    raw = np.clip(raw, 0.0, 1.0).astype(np.float32)
    fits_path = tmp_path / "bayer_syn.fits"
    hdr = fits.Header()
    hdr["BAYERPAT"] = "RGGB"
    fits.writeto(fits_path, raw, header=hdr, overwrite=True)

    loaded = load_image(fits_path)
    assert loaded.raw_bayer is not None

    # Pre-fix baseline: debayering smears single hot pixels into 3x3 blobs detected by sep
    rgb_smear = debayer_array(loaded.raw_bayer, "RGGB")
    det_smear = detect_stars(rgb_smear)
    assert int(np.count_nonzero(det_smear.raw_npix <= 12)) >= 40

    # Fix on raw Bayer BEFORE debayering
    hp_res = remove_hot_pixels_bayer(loaded.raw_bayer, sigma_thresh=8.0)
    assert all(hp_res.mask[hy, hx] for hx, hy in hp_coords)
    assert hp_res.count == 50

    rgb_clean = debayer_array(hp_res.image, "RGGB")
    det_clean = detect_stars(rgb_clean)
    det_xy = np.column_stack([det_clean.x, det_clean.y])
    hp_arr = np.array(hp_coords, dtype=np.float32)
    dists, _ = cKDTree(det_xy).query(hp_arr, k=1)
    surviving = int(np.count_nonzero(dists <= 3.0))
    assert surviving == 0
    assert int(np.count_nonzero(det_clean.raw_npix <= 12)) == 0

    # Stage 1 audit: smeared hot-pixel blobs removed pre-debayer are excused, not real removed stars
    from truesky.backend.truthcheck.audit import audit_stars
    stage1_audit = audit_stars(
        before=det_smear,
        after=det_clean,
        hot_pixel_mask=hp_res.mask,
        hot_pixel_max_npix=12,
        hot_pixel_radius_px=2.0,
    )
    assert stage1_audit.excused_hot_pixels_count >= 40
    assert stage1_audit.removed_count == 0
    assert stage1_audit.kept_count == 40


def test_ai_background_fallback_when_unavailable(tmp_path: Path, monkeypatch) -> None:
    """When AI background is requested but GraXpert/model is absent, fallback is explicit."""
    fits_path = tmp_path / "syn_ai_fallback.fits"
    save_synthetic_fits(fits_path, seed=42)

    monkeypatch.setenv("TRUESKY_GRAXPERT_BIN", "")
    monkeypatch.setenv("TRUESKY_GRAXPERT_MODEL", "/nonexistent/graxpert/model.onnx")

    cleaning = run_cleaning_pipeline(fits_path, use_graxpert=True, calibration_dir=None)
    assert cleaning.background.method == "classic_fallback"
    assert cleaning.background.method_label == "Background: classic method (AI not available)"

    truth = run_truth_check(cleaning)
    assert truth.score.score >= 95.0

    cards = build_explanations(cleaning, truth)
    bg_card = next(c for c in cards if c.id == "background")
    assert "Background: classic method (AI not available)" in bg_card.details
    assert any("classic" in s.lower() and "unavailable" in s.lower() for s in bg_card.sentences)





