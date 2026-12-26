"""Calibrated Hubble astronomical images and extracted spectra.

This complements the generic single-HDU FITS reader with instrument-specific
quality planes, calibrated units, and measurement uncertainties. No network I/O
or optional Astropy import happens at module import. All reported uncertainties
are statistical, assuming independent detector pixels/spectral bins.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "ApertureMeasurement",
    "BandMeasurement",
    "CalibratedImage",
    "CalibratedSpectrum",
    "ContinuumModel",
    "aperture_photometry",
    "fit_continuum",
    "integrate_band",
    "load_hst_image",
    "load_stis_spectrum",
]


def _fits():
    try:
        from astropy import units as u
        from astropy.io import fits
        from astropy.wcs import WCS
    except ImportError as exc:
        raise ImportError(
            "Install astropy or pinneapple[astro] to read astronomical FITS"
        ) from exc
    return fits, WCS, u


def _provenance(path: str | Path, primary, science) -> dict[str, Any]:
    keys = (
        "TELESCOP",
        "INSTRUME",
        "DETECTOR",
        "TARGNAME",
        "ROOTNAME",
        "PROPOSID",
        "CAL_VER",
        "DATE-OBS",
        "TIME-OBS",
        "EXPTIME",
        "FILTER",
        "CCDCHIP",
        "OPT_ELEM",
        "FLUXCORR",
        "PHOTFLAM",
        "APERTURE",
        "PFLTFILE",
        "IDCTAB",
    )
    digest = sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return {
        "filename": Path(path).name,
        "sha256": digest.hexdigest(),
        **{
            k: science.get(k, primary.get(k))
            for k in keys
            if k in primary or k in science
        },
    }


@dataclass(frozen=True)
class CalibratedImage:
    """Electrons/second per pixel, matching standard deviations and quality plane."""

    rate: np.ndarray
    uncertainty: np.ndarray
    dq: np.ndarray
    valid: np.ndarray
    wcs: Any
    provenance: dict[str, Any]
    pixel_area_corrected: bool
    photflam: float | None
    unit: str = "electron / s"


@dataclass(frozen=True)
class CalibratedSpectrum:
    """Extracted STIS spectral row; wavelengths in Angstrom, flux density in FLAM."""

    wavelength: np.ndarray
    flux: np.ndarray
    uncertainty: np.ndarray
    dq: np.ndarray
    valid: np.ndarray
    provenance: dict[str, Any]
    wavelength_unit: str = "Angstrom"
    flux_unit: str = "erg / (s cm2 Angstrom)"


def _mask(dq: np.ndarray, reject_bits: int | None) -> np.ndarray:
    if dq.dtype.kind not in "iu":
        raise ValueError("DQ must be an integer bit field")
    if reject_bits is None:
        return dq == 0
    if not isinstance(reject_bits, int) or reject_bits < 0:
        raise ValueError("reject_bits must be a nonnegative integer bit mask or None")
    return (dq.astype(np.int64) & reject_bits) == 0


def load_hst_image(
    path: str | Path,
    *,
    extver: int = 1,
    pixel_area_map: np.ndarray | None = None,
    reject_bits: int | None = None,
) -> CalibratedImage:
    """Read WFC3/UVIS calibrated SCI/ERR/DQ triplet (FLC/FLT).

    Supply a detector-aligned, strictly positive PAM of exactly the SCI shape
    for point-source aperture photometry. The function never silently assumes
    equal sky-pixel area. Convert both SCI and ERR to count rate; preserve
    the full celestial WCS including distortion tables from the MEF FITS.
    Default rejects *all* nonzero DQ. A caller can specify instrument-specific
    bits only after checking calibration documentation.
    """
    fits, WCS, _ = _fits()
    with fits.open(path, memmap=False) as hdul:
        p = hdul[0].header
        if (
            p.get("TELESCOP") != "HST"
            or p.get("INSTRUME") != "WFC3"
            or p.get("DETECTOR") != "UVIS"
        ):
            raise ValueError("This calibrated image reader supports HST WFC3/UVIS only")
        sci, err, dq_hdu = (hdul[(name, extver)] for name in ("SCI", "ERR", "DQ"))
        if (
            sci.header.get("BUNIT", "").upper() != "ELECTRONS"
            or err.header.get("BUNIT", "").upper() != "ELECTRONS"
        ):
            raise ValueError("Expected calibrated SCI and ERR in ELECTRONS")
        exposure = float(sci.header.get("EXPTIME", p.get("EXPTIME", np.nan)))
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError("Expected positive exposure time")
        if (
            sci.data.ndim != 2
            or sci.data.shape != err.data.shape
            or sci.data.shape != dq_hdu.data.shape
        ):
            raise ValueError("SCI, ERR and DQ image shapes must agree")
        wcs = WCS(sci.header, hdul).celestial
        if not wcs.has_celestial:
            raise ValueError("A valid celestial WCS is required")
        rate = np.array(sci.data, dtype=float) / exposure
        error = np.array(err.data, dtype=float) / exposure
        dq = np.array(dq_hdu.data)
        valid = (
            _mask(dq, reject_bits)
            & np.isfinite(rate)
            & np.isfinite(error)
            & (error > 0)
        )
        provenance = _provenance(path, p, sci.header)
        provenance.update(extver=extver, reject_bits=reject_bits)
        photflam = float(sci.header.get("PHOTFLAM", p.get("PHOTFLAM", np.nan)))
    if pixel_area_map is not None:
        pam = np.asarray(pixel_area_map, dtype=float)
        if pam.shape != rate.shape or not np.all(np.isfinite(pam) & (pam > 0)):
            raise ValueError(
                "PAM must be finite, positive and aligned to the SCI plane"
            )
        rate *= pam
        error *= pam
    return CalibratedImage(
        rate,
        error,
        dq,
        valid,
        wcs,
        provenance,
        pixel_area_map is not None,
        photflam if np.isfinite(photflam) and photflam > 0 else None,
    )


@dataclass(frozen=True)
class ApertureMeasurement:
    flux_rate: float
    flux_rate_uncertainty: float
    background_rate_per_pixel: float
    background_uncertainty: float
    aperture_area_pixels: float
    valid_area_fraction: float
    n_background: int
    flux_density: float | None
    flux_density_uncertainty: float | None
    stmag: float | None
    stmag_uncertainty: float | None


def aperture_photometry(
    image: CalibratedImage,
    *,
    center: tuple[float, float],
    radius: float,
    annulus: tuple[float, float],
    encircled_energy: float | None = None,
    subpixels: int = 16,
    min_valid_fraction: float = 0.98,
) -> ApertureMeasurement:
    """Background-subtracted circular aperture, in 0-based (x,y) pixels.

    Supersampled pixel overlap, sigma-clipped annulus mean; count-rate uncertainty
    incorporates SCI/ERR and background-mean sampling variance. Masked aperture
    area is reported, not reconstructed. No absolute flux/magnitude is returned
    without an explicit encircled-energy correction and PHOTFLAM.
    """
    if not image.pixel_area_corrected:
        raise ValueError(
            "Point-source photometry requires a matched WFC3 UVIS pixel area map"
        )
    x, y = center
    inner, outer = annulus
    if not (
        0 < radius < inner < outer
        and 1 <= subpixels <= 128
        and 0 < min_valid_fraction <= 1
    ):
        raise ValueError("Invalid aperture/annulus/sampling/coverage")
    ny, nx = image.rate.shape
    if not (
        np.isfinite(x)
        and np.isfinite(y)
        and x - outer >= -0.5
        and x + outer <= nx - 0.5
        and y - outer >= -0.5
        and y + outer <= ny - 0.5
    ):
        raise ValueError("Aperture and background annulus must be fully on the image")
    yy, xx = np.indices(image.rate.shape)
    r2 = (xx - x) ** 2 + (yy - y) ** 2
    ann = image.valid & (r2 >= inner**2) & (r2 < outer**2)
    sky = image.rate[ann]
    sky_error = image.uncertainty[ann]
    for _ in range(5):
        if sky.size < 20:
            raise ValueError("Too few valid background pixels")
        med, sigma = np.median(sky), np.std(sky)
        if sigma == 0:
            break
        good = np.abs(sky - med) <= 3 * sigma
        if np.all(good):
            break
        sky, sky_error = sky[good], sky_error[good]
    if sky.size < 20:
        raise ValueError("Too few sigma-clipped background pixels")
    bg = float(np.mean(sky))
    # Use the larger of empirical sampling and propagated ERR variance; do not double count.
    bg_var = max(
        float(np.var(sky, ddof=1) / sky.size), float(np.sum(sky_error**2) / sky.size**2)
    )
    # Evaluate fractional overlap only for aperture/boundary candidate pixels.
    ay, ax = np.nonzero(r2 <= (radius + np.sqrt(0.5)) ** 2)
    offsets = (np.arange(subpixels) + 0.5) / subpixels - 0.5
    weights = np.mean(
        (
            (ax[:, None, None] + offsets[None, :, None] - x) ** 2
            + (ay[:, None, None] + offsets[None, None, :] - y) ** 2
            <= radius**2
        ),
        axis=(1, 2),
    )
    total_area = float(weights.sum())
    good = image.valid[ay, ax] & (weights > 0)
    w, iy, ix = weights[good], ay[good], ax[good]
    area = float(w.sum())
    fraction = area / total_area
    if fraction < min_valid_fraction:
        raise ValueError(f"Insufficient valid aperture area: {fraction:.6f}")
    flux = float(np.sum(w * (image.rate[iy, ix] - bg)))
    sigma = float(
        np.sqrt(np.sum((w * image.uncertainty[iy, ix]) ** 2) + area**2 * bg_var)
    )
    flam = flam_sigma = stmag = mag_sigma = None
    if encircled_energy is not None:
        if not 0 < encircled_energy <= 1 or image.photflam is None:
            raise ValueError("Valid encircled energy and PHOTFLAM required")
        flam = flux * image.photflam / encircled_energy
        flam_sigma = sigma * image.photflam / encircled_energy
        if flam > 0:
            stmag = float(-2.5 * np.log10(flam) - 21.1)
            mag_sigma = float(2.5 / np.log(10) * flam_sigma / flam)
    return ApertureMeasurement(
        flux,
        sigma,
        bg,
        np.sqrt(bg_var),
        area,
        fraction,
        int(sky.size),
        flam,
        flam_sigma,
        stmag,
        mag_sigma,
    )


def load_stis_spectrum(
    path: str | Path, *, extver: int = 1, row: int = 0, reject_bits: int | None = None
) -> CalibratedSpectrum:
    """Read actual calibrated HST/STIS x1d/sx1 row, preserving DQ and ERROR.

    Different echelle orders are not concatenated: a row must be selected.
    Uncalibrated FLUXCORR or incompatible units are refused; output FLAM units
    are standardized using Astropy. Invalid spectral bins stay in the array.
    """
    fits, _, u = _fits()
    with fits.open(path, memmap=False) as hdul:
        p, hdu = hdul[0].header, hdul[("SCI", extver)]
        if p.get("TELESCOP") != "HST" or p.get("INSTRUME") != "STIS":
            raise ValueError("Expected an HST/STIS extracted spectrum")
        if p.get("FLUXCORR", hdu.header.get("FLUXCORR")) != "COMPLETE":
            raise ValueError("STIS flux calibration is not complete")
        if not 0 <= row < len(hdu.data):
            raise ValueError("Spectral row out of range")
        record = hdu.data[row]
        n = int(record["NELEM"])
        if n <= 1:
            raise ValueError("Too few spectral elements")

        def quantity(name, target):
            values = np.asarray(record[name])[:n]
            unit_text = str(hdu.columns[name].unit or "")
            unit_text = {
                "Angstroms": "Angstrom",
                "erg/s/cm**2/Angstrom": "erg / (s cm2 Angstrom)",
            }.get(unit_text, unit_text)
            if not unit_text:
                raise ValueError(f"Missing {name} unit")
            return (values.astype(float) * u.Unit(unit_text)).to_value(target)

        wave = quantity("WAVELENGTH", u.AA)
        flux_unit = u.erg / (u.s * u.cm**2 * u.AA)
        flux, error = quantity("FLUX", flux_unit), quantity("ERROR", flux_unit)
        dq = np.asarray(record["DQ"])[:n].copy()
        if any(a.shape != (n,) for a in (wave, flux, error, dq)):
            raise ValueError("NELEM disagrees with spectral arrays")
        if not np.all(np.isfinite(wave)) or np.any(np.diff(wave) <= 0):
            raise ValueError("Strictly ascending finite wavelength row required")
        valid = (
            _mask(dq, reject_bits)
            & np.isfinite(flux)
            & np.isfinite(error)
            & (error > 0)
        )
        provenance = _provenance(path, p, hdu.header)
        provenance.update(
            extver=extver,
            row=row,
            sporder=int(record["SPORDER"]),
            reject_bits=reject_bits,
        )
    return CalibratedSpectrum(wave, flux, error, dq, valid, provenance)


@dataclass(frozen=True)
class BandMeasurement:
    integral: float
    uncertainty: float
    valid_width_angstrom: float
    coverage: float
    unit: str = "erg / (s cm2)"


def integrate_band(
    spectrum: CalibratedSpectrum, low: float, high: float
) -> BandMeasurement:
    """Trapezoidal flux integral only across adjacent valid samples.

    Clip segments to the requested band using linear interpolation; never bridge
    masked gaps. Use the full linear quadrature weights for independent-bin
    error propagation (a sample shared by adjacent trapezoids is not independent).
    """
    if not np.isfinite(low + high) or low >= high:
        raise ValueError("Invalid wavelength band")
    x = spectrum.wavelength
    dx = np.diff(x)
    a, b = np.maximum(x[:-1], low), np.minimum(x[1:], high)
    good = (b > a) & spectrum.valid[:-1] & spectrum.valid[1:]
    if not np.any(good):
        raise ValueError("No adjacent valid samples in requested band")
    j = np.nonzero(good)[0]
    t0, t1 = (a[j] - x[j]) / dx[j], (b[j] - x[j]) / dx[j]
    right = dx[j] * 0.5 * (t1**2 - t0**2)
    left = b[j] - a[j] - right
    weights = np.zeros_like(x)
    np.add.at(weights, j, left)
    np.add.at(weights, j + 1, right)
    used = weights > 0
    width = float(weights.sum())
    return BandMeasurement(
        float(np.dot(weights[used], spectrum.flux[used])),
        float(np.linalg.norm(weights[used] * spectrum.uncertainty[used])),
        width,
        min(1.0, width / (high - low)),
    )


@dataclass(frozen=True)
class ContinuumModel:
    """Weighted polynomial in centered/scaled wavelength; coefficient covariance."""

    coefficients: np.ndarray
    covariance: np.ndarray
    wavelength_center: float
    wavelength_scale: float
    training_bounds: tuple[float, float]
    points: int
    reduced_chi_squared: float

    def predict(self, wavelength: np.ndarray, *, allow_extrapolation: bool = False):
        x = np.asarray(wavelength, dtype=float)
        lo, hi = self.training_bounds
        if not np.all(np.isfinite(x)):
            raise ValueError("Wavelength must be finite")
        if not allow_extrapolation and np.any((x < lo) | (x > hi)):
            raise ValueError(
                "Continuum prediction outside the fitted wavelength domain"
            )
        a = np.polynomial.polynomial.polyvander(
            (x - self.wavelength_center) / self.wavelength_scale,
            self.coefficients.size - 1,
        )
        return a @ self.coefficients, np.sqrt(
            np.maximum(0.0, np.einsum("...i,ij,...j->...", a, self.covariance, a))
        )


def fit_continuum(
    spectrum: CalibratedSpectrum, windows: list[tuple[float, float]], *, degree: int = 2
) -> ContinuumModel:
    """Fit explicit line-free windows by weighted least squares; no implicit clipping.

    Covariance is conditional on supplied independent Gaussian ERROR values.
    Residual chi-square is reported separately, not altered to imply a good fit.
    The polynomial is an empirical continuum, not a stellar atmosphere model.
    """
    if not isinstance(degree, int) or not 0 <= degree <= 5 or not windows:
        raise ValueError("Require degree 0..5 and at least one training window")
    x = spectrum.wavelength
    use = np.zeros(x.shape, dtype=bool)
    for lo, hi in windows:
        if not np.isfinite(lo + hi) or lo >= hi:
            raise ValueError("Invalid continuum window")
        use |= (x >= lo) & (x <= hi)
    use &= spectrum.valid
    w, y, s = x[use], spectrum.flux[use], spectrum.uncertainty[use]
    if w.size <= degree + 1 or w[-1] <= w[0]:
        raise ValueError("Insufficient valid training samples")
    center, scale = 0.5 * (w[0] + w[-1]), 0.5 * (w[-1] - w[0])
    a = np.polynomial.polynomial.polyvander((w - center) / scale, degree)
    # scale errors/flux together to avoid numerical issues with astronomical FLAM.
    norm = float(np.median(s))
    aw = a / (s / norm)[:, None]
    yw = y / s
    c, _, rank, _ = np.linalg.lstsq(aw, yw, rcond=None)
    if rank != degree + 1:
        raise ValueError("Rank-deficient continuum fit")
    coeff = c * norm
    cov = np.linalg.inv(aw.T @ aw) * norm**2
    chi = float(np.sum(((a @ coeff - y) / s) ** 2) / (w.size - degree - 1))
    return ContinuumModel(
        coeff,
        cov,
        float(center),
        float(scale),
        (float(w[0]), float(w[-1])),
        int(w.size),
        chi,
    )
