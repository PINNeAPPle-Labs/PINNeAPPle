import numpy as np
import pytest
from pinneapple_data.astro.observations import (
    CalibratedImage,
    CalibratedSpectrum,
    aperture_photometry,
    fit_continuum,
    integrate_band,
    load_hst_image,
    load_stis_spectrum,
)


def spectrum(x, flux, err, valid=None):
    x = np.asarray(x, dtype=float)
    valid = np.ones(x.shape, dtype=bool) if valid is None else np.asarray(valid)
    return CalibratedSpectrum(
        x,
        np.asarray(flux, dtype=float),
        np.asarray(err, dtype=float),
        np.zeros(x.shape, dtype=int),
        valid,
        {},
    )


def test_band_clips_and_propagates_shared_bin():
    s = spectrum([0, 1, 2], [1, 2, 3], [1, 1, 1])
    out = integrate_band(s, 0.5, 1.5)
    assert out.integral == pytest.approx(2)
    # Weights are 1/8, 3/4, 1/8.
    assert out.uncertainty == pytest.approx(np.sqrt(2 / 64 + 9 / 16))
    assert out.coverage == 1


def test_band_never_bridges_missing_samples():
    s = spectrum([0, 1, 2, 3, 4], [1] * 5, [1] * 5, [True, True, False, True, True])
    out = integrate_band(s, 0, 4)
    assert out.integral == 2
    assert out.coverage == 0.5
    assert out.uncertainty == 1
    with pytest.raises(ValueError, match="No adjacent"):
        integrate_band(s, 1, 3)


def test_weighted_continuum_fits_small_physical_units_and_refuses_extrapolation():
    x = np.linspace(100.0, 200.0, 21)
    y = (1 + 2 * (x - 150) / 50 + 3 * ((x - 150) / 50) ** 2) * 1e-12
    s = spectrum(x, y, np.full(x.shape, 1e-14))
    model = fit_continuum(s, [(100, 135), (165, 200)], degree=2)
    pred, err = model.predict(x)
    np.testing.assert_allclose(pred, y, atol=1e-26)
    assert np.all(err > 0)
    with pytest.raises(ValueError, match="outside"):
        model.predict(np.array([250.0]))


def test_aperture_known_uniform_background_with_error_and_mask():
    a = np.full((80, 80), 2.0)
    a[40, 40] += 100
    valid = np.ones(a.shape, dtype=bool)
    im = CalibratedImage(
        a, np.ones_like(a), np.zeros_like(a, dtype=int), valid, None, {}, True, 1e-19
    )
    out = aperture_photometry(
        im, center=(40.0, 40.0), radius=3, annulus=(8, 12), encircled_energy=0.8
    )
    assert out.flux_rate == pytest.approx(100)
    assert out.background_rate_per_pixel == 2
    assert out.flux_rate_uncertainty > 0
    assert out.flux_density == pytest.approx(100 * 1e-19 / 0.8)
    valid[40, 40] = False
    with pytest.raises(ValueError, match="valid aperture"):
        aperture_photometry(im, center=(40.0, 40.0), radius=3, annulus=(8, 12))


def test_image_fits_triplet_units_wcs_and_dq(tmp_path):
    afits = pytest.importorskip("astropy.io.fits")
    from astropy.wcs import WCS

    p = afits.PrimaryHDU()
    p.header.update(
        TELESCOP="HST", INSTRUME="WFC3", DETECTOR="UVIS", EXPTIME=2.0, PHOTFLAM=1e-19
    )
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [5.0, 5.0]
    w.wcs.crval = [10.0, 20.0]
    w.wcs.cdelt = [-0.001, 0.001]
    header = w.to_header()
    header["BUNIT"] = "ELECTRONS"
    a = np.full((10, 10), 10.0)
    q = np.zeros(a.shape, dtype=np.int16)
    q[3, 3] = 16
    filename = tmp_path / "im.fits"
    afits.HDUList(
        [
            p,
            afits.ImageHDU(a, header=header, name="SCI"),
            afits.ImageHDU(np.full_like(a, 4.0), header=header, name="ERR"),
            afits.ImageHDU(q, name="DQ"),
        ]
    ).writeto(filename)
    im = load_hst_image(filename, pixel_area_map=np.full(a.shape, 1.1))
    assert im.rate[2, 2] == pytest.approx(5.5)
    assert im.uncertainty[2, 2] == pytest.approx(2.2)
    assert not im.valid[3, 3]
    sky = im.wcs.pixel_to_world(4, 4)
    assert sky.ra.deg == pytest.approx(10.0)
    assert sky.dec.deg == pytest.approx(20.0)
    assert len(im.provenance["sha256"]) == 64
    with pytest.raises(ValueError, match="PAM"):
        load_hst_image(filename, pixel_area_map=np.ones((2, 2)))
    with pytest.raises(ValueError, match="pixel area map"):
        aperture_photometry(
            load_hst_image(filename), center=(4.0, 4.0), radius=1, annulus=(2, 3)
        )


def test_stis_fits_vector_row_and_dq(tmp_path):
    afits = pytest.importorskip("astropy.io.fits")
    p = afits.PrimaryHDU()
    p.header.update(TELESCOP="HST", INSTRUME="STIS", FLUXCORR="COMPLETE")

    def col(name, arr, fmt, unit=None):
        return afits.Column(name=name, array=np.asarray(arr), format=fmt, unit=unit)

    cols = [
        col("NELEM", [4], "I"),
        col("SPORDER", [1], "I"),
        col("WAVELENGTH", [[100, 101, 102, 103]], "4D", "Angstrom"),
        col("FLUX", [[1e-12, 2e-12, 3e-12, 4e-12]], "4D", "erg / (s cm2 Angstrom)"),
        col("ERROR", [[1e-14] * 4], "4D", "erg / (s cm2 Angstrom)"),
        col("DQ", [[0, 16, 0, 0]], "4I"),
    ]
    filename = tmp_path / "s.fits"
    afits.HDUList([p, afits.BinTableHDU.from_columns(cols, name="SCI")]).writeto(
        filename
    )
    s = load_stis_spectrum(filename)
    np.testing.assert_allclose(s.wavelength, [100, 101, 102, 103])
    np.testing.assert_array_equal(s.valid, [True, False, True, True])
    assert s.flux[1] == pytest.approx(2e-12)
    with pytest.raises(ValueError, match="out of range"):
        load_stis_spectrum(filename, row=3)


def test_archival_science_files_if_available():
    """Offline default; integration tests use the actual archive files explicitly."""
    import os
    from pathlib import Path

    afits = pytest.importorskip("astropy.io.fits")
    where = os.environ.get("PINNEAPPLE_HST_OBSERVATIONS")
    if where is None:
        pytest.skip("Set PINNEAPPLE_HST_OBSERVATIONS to the documented input directory")
    where = Path(where)
    pam = afits.getdata(where / "UVIS2wfc3_map.fits", ext=1)[:512, :513]
    im = load_hst_image(where / "ibcda4d0q_flc.fits", pixel_area_map=pam)
    assert (
        im.provenance["sha256"]
        == "09832e3655b03a04ce592cf52009fadeb553299f596b4c778b1b52aa80e7e079"
    )
    phot = aperture_photometry(
        im,
        center=(289.940, 285.934),
        radius=10,
        annulus=(155, 165),
        encircled_energy=0.91,
        subpixels=64,
    )
    assert abs(phot.flux_rate / 103300.375759 - 1) < 1e-3
    assert abs(phot.stmag - 13.606843) < 0.001
    s = load_stis_spectrum(where / "o8v502010_x1d.fits")
    assert (
        s.provenance["sha256"]
        == "8c01972dbbbf8327a77991d174076b164df49f0fec37c9a961f2fadd22057fbb"
    )
    assert len(s.wavelength) == 1024 and np.sum(s.valid) == 945
    band = integrate_band(s, 1400, 1600)
    assert band.integral == pytest.approx(1.8731123385220053e-10, rel=1e-8, abs=1e-20)
    assert band.coverage == pytest.approx(0.9504665327)
