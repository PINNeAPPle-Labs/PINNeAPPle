- **The production card records which data, which code and which seed.** `lpm_stages.fit` now writes `commit` and
  `dataset.id` (the SHA-256 of the dataset's manifest) into the card it already wrote, and `trace(card)` answers the
  question in one call, naming what is still missing when something is. The v2 card had both fields and only a test
  ever called it, so the 89 cards in `docs/campaign/evidencia-lpm.md` carry an empty "semente" column and the
  catalogue paired results to datasets by directory -- which is the same as saying "probably this one".
- `scripts/lpm_card_migrate.py` completes the cards already on disk: it adds `commit`, `dataset.id` and the top-level
  `seed` and **changes nothing else** -- every measurement, split and environment block is copied through, a field that
  is already there keeps its value (a card that recorded its own commit measured with that commit), and what cannot be
  derived from a run whose dataset directory is gone is reported as still missing rather than invented. A dry run is
  the default; `--apply` leaves a `.bak` beside each card it rewrites.
- `python -m pinneapple_neural.lpm_stages.card trace CARD.json` prints the identity of a card and exits non-zero when
  it is incomplete, so a campaign can gate on "every result leads back to its data" instead of on a column somebody
  remembers to read.
