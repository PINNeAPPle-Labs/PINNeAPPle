# Real Hubble observational science: measured images and spectra

This example complements PINNeAPPle's existing generic FITS/PhysicalSample
reader. It analyzes two **real, public NASA/ESA Hubble exposures**, not simulated
astronomical data or orbit-system imagery.

## Reproduce

Install the existing PINNeAPPle astronomy extra, or Astropy and Matplotlib
alongside an editable install of PINNeAPPle. Python 3.12, Astropy 7.2.4 and NumPy
2.3.5 were used in this run. From the repository root:

```bash
python -m pip install -e . astropy matplotlib
mkdir -p hst_inputs
curl --fail --location 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/ibcda4d0q_flc.fits' -o hst_inputs/ibcda4d0q_flc.fits
curl --fail --location 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/o8v502010_x1d.fits' -o hst_inputs/o8v502010_x1d.fits
curl --fail --location 'https://raw.githubusercontent.com/spacetelescope/hst_notebooks/main/notebooks/WFC3/uvis_time_dependent_photometry/UVIS2wfc3_map.fits' -o hst_inputs/UVIS2wfc3_map.fits
curl --fail --location 'https://ssb.stsci.edu/cdbs/calspec/grw_70d5824_stiswfcnic_003.fits' -o hst_inputs/grw_70d5824_stiswfcnic_003.fits
python examples/astronomy/hst_observations/run.py --inputs hst_inputs --output hst_results
PINNEAPPLE_HST_OBSERVATIONS=hst_inputs pytest tests/test_astro_observations.py -q
```

The runner verifies all four source SHA-256 digests before using them. MAST may
reprocess archival exposures; a changed byte stream is intentionally refused by
this pinned reproduction, not claimed to be the same calibration. The reusable
readers accept other compatible calibrated WFC3 UVIS / STIS FITS products and
record their source hashes.

## Scientific APIs

```python
from astropy.io import fits
from pinneapple_data.astro import observations as obs

# This specific C512C UVIS2 aperture needs this precise calibration-map crop.
pam = fits.getdata("hst_inputs/UVIS2wfc3_map.fits", ext=1)[:512, :513]
image = obs.load_hst_image("hst_inputs/ibcda4d0q_flc.fits", pixel_area_map=pam)
phot = obs.aperture_photometry(
    image, center=(289.940, 285.934), radius=10, annulus=(155,165),
    encircled_energy=.91, subpixels=64,
)
print(phot.stmag, phot.stmag_uncertainty)
print(image.wcs.pixel_to_world(289.940, 285.934))

spectrum = obs.load_stis_spectrum("hst_inputs/o8v502010_x1d.fits")
band = obs.integrate_band(spectrum,1400,1600)
model = obs.fit_continuum(spectrum,[(1300,1420),(1510,1680)],degree=2)
print(band.integral, band.uncertainty, band.coverage)
print(model.predict([1440., 1460.]))
```

The image reader joins matching SCI/ERR/DQ extensions, converts electrons to
electrons/s, retains the FITS distortion-aware celestial WCS and applies the
caller-supplied matched pixel-area map to both signal and uncertainty. It refuses
point-source measurement without that map. The photometry uses fractional
aperture pixels, a sigma-clipped annular background, explicit DQ masking, a
minimum valid-area condition, and optional encircled-energy/PHOTFLAM calibration.

The STIS reader supports an explicitly selected extracted spectral row (one
order, not a silent echelle merge), requires completed flux calibration and
compatible wavelength/flux/error units, retains quality flags, and reports
band coverage rather than bridging missing pixels. The polynomial fit uses
weighted least squares with coefficient covariance and rejects unrequested
extrapolation. It is an empirical continuum model, not a physical white-dwarf
atmosphere model. The 1430–1500 Angstrom interval was held out entirely.

## Measurement validation

| Comparison | Result |
| --- | --- |
| WFC3 GD153 aperture count rate (strict DQ) | 103296.5277 ± 333.7846 electrons/s |
| STScI independently published method reference | 103300.375759 electrons/s |
| strict DQ deviation | −0.003725% |
| notebook-compatible unmasked method (diagnostic only) | 103300.4147 electrons/s |
| ST magnitude / published reference | 13.606883 ± 0.003508 / 13.606843 |
| celestial WCS inverse round trip | 1.314e−9 pixels |
| STIS FUV spectrum / retained bins | 1024 / 945 |
| 1300–1680 Å comparison against CALSPEC, 626 matched bins | median +0.711%; relative-residual RMS 2.367% |
| measured 1400–1600 Å integrated flux | (1.8731123e−10 ± 1.74112e−13) erg/s/cm², 95.047% wavelength coverage |
| weighted degree-2 continuum fit | 476 training, 117 held-out samples; holdout relative L2 2.197%; training reduced chi-square 2.289 |

The CALSPEC comparison is cross-product consistency, not statistically
independent instrumental validation: STIS-derived CALSPEC includes HST
measurements and common calibration. The reference FITS header marks DATAQUAL
1 as good and 0 as bad; the UV range is measured STIS data. We require both
bracketing reference points to be good before interpolating. No comparison
uses model-extrapolated near-infrared wavelengths. We do not infer stellar
temperature, chemical composition, or velocity from these broad-band data.
The fit's reduced chi-square above one reveals remaining continuum structure;
the covariance is conditional on the supplied statistical measurement errors
and model form, not total astrophysical uncertainty.

Error propagation assumes diagonal pixel/bin errors; correlations, absolute
calibration systematics, encircled-energy uncertainty, PAM uncertainty, and
reference-spectrum systematics are **not** included. Masked aperture flux is
not imputed. The CALSPEC reference itself records broadband systematics.
The WFC3 PAM is aligned to this exact subarray; arbitrary subarray crops
must be supplied from the correct detector mapping.

## Data provenance and references

- HST WFC3 UVIS GD153 F606W, dataset ibcda4d0q, proposal 11903, observation
  2009-12-05 13:31:11, exposure 1 s, calibration CALWF3 3.8.0 Aug 24 2026.
- HST STIS FUV-MAMA GRW+70D5824 G140L, dataset o8v502010, proposal 10033,
  observation 2004-02-18 13:22:45, exposure 204 s, CALSTIS 3.6.1 Nov 2 2026.
- Hubble public archival science exposures: NASA/ESA Hubble Space Telescope,
  STScI MAST. [MAST data-use policy](https://archive.stsci.edu/publishing/data-use)
  assigns public-domain CC0 to these public mission data; [mission
  acknowledgements](https://archive.stsci.edu/publishing/mission-acknowledgements)
  apply. Individual exposure identifiers and hashes are pinned in run.py;
  no individual dataset DOI was assigned or fabricated.
- WFC3 instrument team,
  [time-dependent photometry tutorial](https://spacetelescope.github.io/hst_notebooks/notebooks/WFC3/uvis_time_dependent_photometry/uvis_timedep_phot.html):
  independently published GD153 centroids, aperture geometry, and count-rate
  benchmark; [pixel-area calibration documentation](https://www.stsci.edu/hst/instrumentation/wfc3/data-analysis/pixel-area-maps).
  The notebook repository declares BSD-3-Clause; the source PAM is fetched from
  the instrument team's notebook directory and not bundled in this repository.
- STIS [data format](https://hst-docs.stsci.edu/stisdhb/chapter-2-stis-data-structure/2-3-stis-file-structures)
  and [extracted spectra analysis](https://hst-docs.stsci.edu/stisdhb/chapter-5-stis-data-analysis/5-5-working-with-extracted-spectra).
- [CALSPEC reference database](https://www.stsci.edu/hst/instrumentation/reference-data-for-calibration-and-tools/astronomical-catalogs/calspec),
  file grw_70d5824_stiswfcnic_003.fits, written 2021-03-02. References:
  Bohlin et al., 2014, [DOI 10.1086/677655](https://doi.org/10.1086/677655);
  Bohlin et al., 2020, [DOI 10.3847/1538-3881/ab94b4](https://doi.org/10.3847/1538-3881/ab94b4).
  CALSPEC is fetched directly from STScI and not redistributed here.

The observations were retrieved anonymously on 2026-12-26 UTC.

## Outputs

- results.json: instrument metadata, hashes, measurement statistics.
- observation_measurements.npz: derived science image (rate, ERR, DQ, aligned
  PAM), spectral wavelength, flux, ERR and DQ; reference comparison and heldout masks.
- continuum_model.npz: actual fitted coefficient vector, covariance, scale,
  training bounds and metrics. It contains arrays, never pickled code.
- hst_observations.png: calibrated image and spectrum against reference; continuum fit with heldout measurements.
- hst_psf_surface.png: 3D signal-intensity representation, **not** the physical
  shape of the star and not a spacecraft CAD model.

To restore the fitted model safely:
```python
import numpy as np
from pinneapple_data.astro.observations import ContinuumModel
with np.load("hst_results/continuum_model.npz", allow_pickle=False) as m:
    fit = ContinuumModel(
        m["coefficients"], m["covariance"], m["wavelength_center"].item(),
        m["wavelength_scale"].item(), tuple(m["training_bounds"]),
        m["points"].item(), m["reduced_chi_squared"].item(),
    )
print(fit.predict([1440., 1460.]))
```
