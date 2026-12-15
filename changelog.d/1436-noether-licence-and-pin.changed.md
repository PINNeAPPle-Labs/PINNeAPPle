- **Behavior:** the the imported operator framework bridge is now pinned to the version it was read against, and reads that version's API
  (#1436). `emmiai-noether>=2026.4.0,<2026.5`; `PINNED_NOETHER_VERSION` in the bridge; `NOETHER_LICENCE` in
  `pinneapple_neural._licencas` records the licence as it actually is — the **an external vendor Non-Production License (ENPL,
  `LicenseRef-ENPL`)**, adapted from Mistral's MNPL, which forbids supplying the software, its derivatives or its model
  outputs in the course of a commercial activity, including through a hosted service — read on 2026-12-10 from the
  repository's `LICENSE.txt` and the CC BY-NC 4.0 model card of the AB-UPT weights. Four of the eight config lookups
  the bridge attempted resolved to nothing against the pinned wheel (`ABUPTConfig` is `AnchorBranchedUPTConfig`,
  `AeroTransformConfig` is `AeroTransformerConfig`, and the aerodynamics configs live in `noether.modeling.models`),
  so `NoetherABUPT` and the four aero wrappers were built without their config class. `tests/test_noether_pin.py` holds
  the extra, the record and the bridge to the same version and fails once the licence record is a year old; a
  `.github/workflows/noether.yml` job installs the pin on Python 3.12 and runs both suites.
