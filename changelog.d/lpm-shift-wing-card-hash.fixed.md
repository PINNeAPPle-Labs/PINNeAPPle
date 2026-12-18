- The zoo manifest now records the size and SHA-256 of `models/lpm_shift_wing/model_card.json` as it ships. The prose
  repair in `787d68145` rewrote the card without updating the manifest, so reading the card offline raised
  `ChecksumMismatchError`, `pinneapple_data.registry` listed `lpm_shift_wing` with an empty licence, and
  `tests/test_data_registry.py` failed on the repository's own tree.
