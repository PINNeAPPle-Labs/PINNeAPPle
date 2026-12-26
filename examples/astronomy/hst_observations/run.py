"""Reproduce two public NASA/ESA Hubble observations, no synthetic data.

Run with Python after obtaining the four inputs described in README.md.
Outputs are a JSON measurement report, NPZ fitted model and plots. No input
archive data is silently reprocessed or downloaded by the library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import astropy
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.colors import AsinhNorm
from matplotlib.patches import Circle
from pinneapple_data.astro.observations import (
    aperture_photometry,
    fit_continuum,
    integrate_band,
    load_hst_image,
    load_stis_spectrum,
)

SOURCE_FILES = {
    "ibcda4d0q_flc.fits": (
        "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/ibcda4d0q_flc.fits",
        "09832e3655b03a04ce592cf52009fadeb553299f596b4c778b1b52aa80e7e079",
    ),
    "o8v502010_x1d.fits": (
        "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/o8v502010_x1d.fits",
        "8c01972dbbbf8327a77991d174076b164df49f0fec37c9a961f2fadd22057fbb",
    ),
    "UVIS2wfc3_map.fits": (
        "https://raw.githubusercontent.com/spacetelescope/hst_notebooks/main/notebooks/WFC3/uvis_time_dependent_photometry/UVIS2wfc3_map.fits",
        "a5738b6cad94ac6fa69aa38c8f610808454464762be9a84d9bac795a3f974b14",
    ),
    "grw_70d5824_stiswfcnic_003.fits": (
        "https://ssb.stsci.edu/cdbs/calspec/grw_70d5824_stiswfcnic_003.fits",
        "6faea1017d3beb7c77f4c48a5d5b8f75abf2c0386a2f99a72111eaa688211c40",
    ),
}


def run(inputs: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    for name, (_, digest) in SOURCE_FILES.items():
        if hashlib.sha256((inputs / name).read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Source bytes differ from the pinned evaluated data: {name}"
            )
    pam = fits.getdata(inputs / "UVIS2wfc3_map.fits", ext=1)[:512, :513].copy()
    center = (289.940, 285.934)
    kwargs = {
        "center": center,
        "radius": 10,
        "annulus": (155, 165),
        "encircled_energy": 0.91,
        "subpixels": 64,
    }
    image = load_hst_image(inputs / "ibcda4d0q_flc.fits", pixel_area_map=pam)
    phot = aperture_photometry(image, **kwargs)
    # Reproduce the STScI notebook's unmasked photometry for the method comparison only.
    phot_unmasked = aperture_photometry(
        load_hst_image(
            inputs / "ibcda4d0q_flc.fits", pixel_area_map=pam, reject_bits=0
        ),
        **kwargs,
    )
    coord = image.wcs.pixel_to_world(*center)
    px, py = image.wcs.world_to_pixel(coord)
    spec = load_stis_spectrum(inputs / "o8v502010_x1d.fits")
    model = fit_continuum(spec, [(1300, 1420), (1510, 1680)], degree=2)
    x, y = spec.wavelength, spec.flux
    test = (x >= 1430) & (x <= 1500) & spec.valid
    pred, _err = model.predict(x[test])
    holdout = float(np.linalg.norm(pred - y[test]) / np.linalg.norm(y[test]))
    band = integrate_band(spec, 1400, 1600)
    # CALSPEC is a composite reference spectrum sharing HST/STIS calibration.
    with fits.open(inputs / "grw_70d5824_stiswfcnic_003.fits") as h:
        ref = h[1].data
        # Require both reference data-quality endpoints good. Never silently bridge
        # rejected bins or use the near-IR model extension in the UV comparison.
        ref_x = np.asarray(ref["WAVELENGTH"], dtype=float)
        ref_y = np.asarray(ref["FLUX"], dtype=float)
        idx = np.clip(np.searchsorted(ref_x, x), 1, len(ref_x) - 1)
        reference_ok = (ref["DATAQUAL"][idx - 1] == 1) & (ref["DATAQUAL"][idx] == 1)
        reference = np.interp(x, ref_x, ref_y)
        comparison = (
            spec.valid & (x >= 1300) & (x <= 1680) & reference_ok & (reference > 0)
        )
        # CALSPEC DATAQUAL convention checked separately in README.
        if comparison.sum() < 100:
            raise ValueError("Insufficient usable CALSPEC points")
    difference = (y[comparison] - reference[comparison]) / reference[comparison]
    report = {
        "scope": "Scientific astronomical observations; detector statistical uncertainties only.",
        "versions": {"astropy": astropy.__version__, "numpy": np.__version__},
        "sources": {k: {"url": v[0], "sha256": v[1]} for k, v in SOURCE_FILES.items()},
        "image": {
            **image.provenance,
            "measurement": asdict(phot),
            "notebook_unmasked": asdict(phot_unmasked),
            "published_reference_count_rate": 103300.375759,
            "published_reference_stmag": 13.606843,
            "count_rate_relative_difference": float(phot.flux_rate / 103300.375759 - 1),
            "sky_ra_deg": float(coord.ra.deg),
            "sky_dec_deg": float(coord.dec.deg),
            "wcs_round_trip_error_pixels": float(
                np.hypot(px - center[0], py - center[1])
            ),
        },
        "spectrum": {
            **spec.provenance,
            "points": len(x),
            "valid_points": int(spec.valid.sum()),
            "calspec_comparison_points": int(comparison.sum()),
            "calspec_median_relative_difference": float(np.median(difference)),
            "calspec_relative_residual_rms": float(np.sqrt(np.mean(difference**2))),
            "band": asdict(band),
            "continuum": {
                "training_points": model.points,
                "heldout_points": int(test.sum()),
                "holdout_relative_l2": holdout,
                "reduced_chi_squared": model.reduced_chi_squared,
            },
        },
    }
    np.savez_compressed(
        output / "continuum_model.npz",
        coefficients=model.coefficients,
        covariance=model.covariance,
        wavelength_center=model.wavelength_center,
        wavelength_scale=model.wavelength_scale,
        training_bounds=model.training_bounds,
        points=model.points,
        reduced_chi_squared=model.reduced_chi_squared,
    )
    np.savez_compressed(
        output / "observation_measurements.npz",
        image_rate=image.rate.astype(np.float32),
        image_sigma=image.uncertainty.astype(np.float32),
        image_dq=image.dq,
        pam=pam,
        wavelength=x,
        flux=y,
        sigma=spec.uncertainty,
        dq=spec.dq,
        reference_flux=reference,
        reference_comparison_mask=comparison,
        holdout_mask=test,
    )
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(14, 8), layout="constrained", facecolor="#0c1524")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 1])
    ax = fig.add_subplot(gs[:, 0], projection=image.wcs)
    v = np.ma.array(image.rate, mask=~image.valid)
    im = ax.imshow(
        v,
        origin="lower",
        cmap="magma",
        norm=AsinhNorm(linear_width=3, vmin=-5, vmax=1000),
    )
    for r, ls in [(10, "-"), (155, "--"), (165, "--")]:
        ax.add_patch(
            Circle(
                center,
                r,
                fill=False,
                color="#79e4df",
                linestyle=ls,
                lw=1.2,
                transform=ax.get_transform("pixel"),
            )
        )
    ax.set_title(
        "HST WFC3 / UVIS • GD153 • F606W\n2009-12-05 | real calibrated detector image"
    )
    ax.set_ylabel("Declination")
    ax.set_xlabel("Right ascension")
    fig.colorbar(im, ax=ax, shrink=0.8, label="electron / s (PAM corrected)")
    ax.text(
        0.02,
        0.02,
        f"Aperture STmag {phot.stmag:.5f} ± {phot.stmag_uncertainty:.5f}",
        transform=ax.transAxes,
        color="white",
        fontsize=10,
        bbox={"facecolor": "#0c1524", "alpha": 0.8},
    )
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(
        x,
        np.where(spec.valid, y, np.nan) * 1e12,
        color="#78d9f5",
        lw=0.75,
        label="HST STIS observed",
    )
    ax2.plot(
        x,
        np.where(comparison, reference, np.nan) * 1e12,
        color="#f3be63",
        lw=1,
        label="CALSPEC reference",
    )
    masked = ~spec.valid
    ax2.scatter(
        x[masked],
        y[masked] * 1e12,
        s=5,
        c="#e06c75",
        alpha=0.65,
        label="masked DQ / uncertainty",
    )
    ax2.set_ylabel("Flux density (10⁻¹² FLAM)")
    ax2.set_title("HST STIS / FUV • GRW+70D5824 • 2004-02-18")
    ax2.set_xlabel("Wavelength (Å)")
    ax2.legend(fontsize=8)
    ax3 = fig.add_subplot(gs[1, 1])
    fit_range = (x >= model.training_bounds[0]) & (x <= model.training_bounds[1])
    p, ps = model.predict(x[fit_range])
    ax3.errorbar(
        x[test],
        y[test] * 1e12,
        yerr=spec.uncertainty[test] * 1e12,
        fmt=".",
        ms=2,
        alpha=0.5,
        color="#f3be63",
        label="held-out observations",
    )
    ax3.plot(x[fit_range], p * 1e12, color="#78d9f5", label="weighted continuum")
    ax3.fill_between(
        x[fit_range],
        (p - ps) * 1e12,
        (p + ps) * 1e12,
        color="#78d9f5",
        alpha=0.3,
        label="model ±1σ (statistical)",
    )
    ax3.set_xlim(1300, 1680)
    ax3.set_xlabel("Wavelength (Å)")
    ax3.set_ylabel("Flux density (10⁻¹² FLAM)")
    ax3.set_title(f"Continuum fit | held-out relative L2 {holdout * 100:.2f}%")
    ax3.legend(fontsize=8)
    fig.suptitle(
        "PINNeAPPle | Observational astronomy: archive → calibrated measurement → uncertainty",
        fontsize=16,
    )
    fig.savefig(output / "hst_observations.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    # False-colour intensity surface: observed signal, not reconstructed 3D stellar shape.
    fig = plt.figure(figsize=(9, 7), facecolor="#0c1524")
    ax = fig.add_subplot(111, projection="3d")
    yy, xx = np.indices((51, 51))
    x0, y0 = round(center[0]) - 25, round(center[1]) - 25
    v = image.rate[y0 : y0 + 51, x0 : x0 + 51]
    valid = image.valid[y0 : y0 + 51, x0 : x0 + 51]
    z = np.where(valid, np.arcsinh(np.maximum(v, 0) / 3), np.nan)
    ax.plot_surface(
        xx - 25, yy - 25, z, cmap="magma", linewidth=0, antialiased=True, alpha=0.95
    )
    ax.set_title(
        "GD153 measured point-spread function\nSignal-intensity surface • not physical stellar geometry",
        color="white",
    )
    ax.set_xlabel("Detector x offset (px)")
    ax.set_ylabel("Detector y offset (px)")
    ax.set_zlabel("asinh(count rate / 3)")
    ax.view_init(elev=31, azim=-56)
    fig.savefig(
        output / "hst_psf_surface.png",
        dpi=150,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
    )
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.output)
