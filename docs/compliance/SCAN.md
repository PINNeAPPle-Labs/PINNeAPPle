# How the licence scan was run

The findings in [`license_scan.json`](license_scan.json) come from a real ScanCode run, not from reading
metadata. This page records the tool, the scope and the filtering so the result can be reproduced and argued
with.

## Tool

- ScanCode Toolkit **33.0.0** (output format 4.1.0, SPDX licence list 3.28), installed in a dedicated Python 3.11
  environment (`scancode-toolkit`, with `libmagic` and `pluggy<1.7`).
- Command, per top-level source directory (ScanCode takes codebase roots, not a list of files):

```bash
scancode -l --json-pp <shard>.json --processes 4 --strip-root --timeout 60 \
  --ignore '*.png' --ignore '*.jpg' ... --ignore '*/node_modules/*' --ignore '*/__pycache__/*' \
  <directory>
```

Directories scanned: every `pinneapple_*` package, `scripts`, `tools`, `apps`, `benchmarks`, `tests` and
`.github`. Binary/asset extensions (images, meshes, HDF5, weights, archives, notebooks, PDFs, videos, databases)
were ignored; `docs/` was excluded because it carries prose and generated pages, not the source of the library.
The per-directory JSON shards are merged by `scripts/compliance/scan_report.py`; the raw shards are kept outside
the repository (they are large and are an input, not a record) and regenerated with the command above.

## Filtering

A Scancode match is **substantive** when it is an actual licence text, a header or an SPDX tag: rule relevance
>= 80 and matched length >= 10, or an explicit licence-tag rule (`spdx`, `license_id`, `license_tag`, `copyright`,
`license_ref`). Bare-word rules (`gpl_bare_word_only`, relevance 50, one word) are **keyword-only matches** and are
counted apart — the word "GPL" in `scripts/compliance/policy.py` explains a licence class, it is not a claim that
the file is GPL.

The report keeps, per substantive finding, the file, line, ScanCode expression, the canonical SPDX expression the
policy classified, the category, the verdict and the evidence rule. Paths are restored to the repository root
(ScanCode reports them relative to the input directory).

## Verdicts and triage

- public-domain and permissive: `allowed`;
- weak copyleft: `review`;
- strong/network copyleft, non-commercial, source-available restriction, proprietary and unknown: `blocked`.

A blocked or review finding is `waived` only when [`scan_triage.json`](scan_triage.json) has an entry naming the
path (glob), the category or licence, the reason, the approver and the date. `scan_report.py --check` fails on an
untriaged blocked finding and on a stale triage entry that matches nothing. The 21 waived findings of the
2026-12-15 run are documentation, captured solver logs, catalogue metadata, licence-detection regular expressions
and test fixtures; no copyleft source code was found.
