- `pinneapple_data.adapters.load_well_volumes`: The Well's 16 scenario families read into the same dense-volume format
  `load_dense_volumes` already produces for a `.splash` case -- `(T, C, nz, ny, nx)` float32 frames and their times --
  from a local HDF5 file or straight from a Hugging Face `resolve` URL through the range-request reader, so a 2-21 GB
  scenario costs the trajectory asked for and not the file. The two layout differences are handled here rather than by
  every caller: the component axis moves from before the spatial axes to after time, and the spatial axes come back
  reversed so `x` is the last. `channel_names` picks channels from the metadata alone, and `well_file_url` /
  `discover_well_files` build and list a split's URLs (`huggingface_hub` stays an extra).
- `pinneapple_data.adapters.persistence_baseline`: the `u(t+1) = u(t)` baseline every model on The Well's leaderboard
  has to beat, scored with the definitions this library already publishes -- VRMSE per time level then averaged,
  nRMSE, and the binned spectral MSE -- plus the per-level curves.
- `pinneapple_analysis.validation.field_metrics.binned_spectral_mse`: the scale-by-scale half of The Well's reporting,
  the radially averaged power spectra of prediction and target binned into 16 log-spaced wavenumber bins by default,
  with the constant mode kept in the first bin. Parsed from the paper's definition on this library's own shell
  spectra, so the bin energies still sum to `mean(u^2)`.
- `pinneapple_catalog.resources`: The Well registered dataset by dataset (`the_well/<dataset>`, 24 Hub repositories)
  instead of only as one collection entry, each with the licence its own card carries and its `hf_repo` for `fetch`.
  The four whose cards state no licence -- `MHD_64`, `euler_multi_quadrants_openBC`, `turbulent_radiative_layer_3D`,
  `supernova_explosion_128` -- stay `unverified` and therefore research-only through the commercial gate, instead of
  inheriting the collection's CC BY 4.0.

What is measured and what is not: the round trip (shapes, channels and times against the HDF5 metadata), the two axis
conventions and the persistence baseline's VRMSE are tested against a file written to The Well's layout by
`tests/pinneapple_data/test_well_adapter.py`, with the baseline's VRMSE checked against its closed form. Nothing in
the suite downloads a scenario: the Hub path and the comparison of the baseline with the published per-dataset number
need the real file, and are stated as such in the module docstring.
