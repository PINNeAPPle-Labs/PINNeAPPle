# Study registry — the audit before any reproduction

The 100 studies tracked in [issue #3150](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3150)
cannot all be started the same way: some are open access with published data, some are behind a
paywall, some are a dataset record and not a paper. This folder answers that question once, from
public metadata, so the work goes where it can actually be finished.

| File | What it is |
|---|---|
| [`sources.json`](sources.json) | the backlog as the issue lists it: 100 numbered studies, each with its link, plus the manual columns (`status`, `data_availability`, `code_url`, `note`) |
| [`audit.py`](audit.py) | resolves each link through Crossref, OpenAlex and arXiv and writes the two files below |
| [`registry.json`](registry.json) | the audit result, one record per study, with the provenance of every field |
| [`REGISTRY.md`](REGISTRY.md) | the same result as a table by round, for reading in the issue |

```bash
python benchmarks/industrial/registry/audit.py                # query and rewrite both files
python benchmarks/industrial/registry/audit.py --offline      # re-classify from the cache
python benchmarks/industrial/registry/audit.py --only 8       # one study at a time while working
python -m pytest benchmarks/industrial/registry/test_audit.py -q
```

Responses are cached in `_cache/` (git-ignored). Only public metadata endpoints are queried — no
publisher page is scraped, no credential is used, and nothing is downloaded beyond the JSON answer.

## What an entry means

- **open** — a full text is reachable, and the record says which version and under which licence.
  This is a necessary condition for a reproduction, never evidence of one.
- **closed** — no open location exists. The row stays open on the issue with the access it needs;
  it cannot be audited from an abstract, so it cannot be reproduced yet.
- **blocked** — the link does not answer automated clients (a session or a bot check is in the
  way). Resolved by hand, or through the DOI the title search proposes.
- **open (landing)** — the page answers but it is a dataset, a documentation site or a landing
  page, not a paper to be audited.

A DOI proposed by title search carries `resolved_doi` and `resolve_overlap`; below 0.5 agreement
it is recorded as a candidate and nothing is claimed from it. The issue titles are short, and a
wrong citation is worse than a missing one.

## Why the audit comes first

The issue's acceptance criteria are strict on purpose: an exact reproduction needs the authors'
geometry, boundary conditions, parameters, splits, seeds and solver settings, and a claim of
reproduction on substitute data is not a reproduction. Reading those out of a PDF needs the PDF.
Doing this once, for all 100, keeps the priority order honest: a study that moves to the front of
the queue has to be one that can be read.

What the audit cannot decide — whether the data and code exist, whether the protocol is complete —
is written into `sources.json` by hand, per study, after the full text is read. That is what the
benchmark folders under `benchmarks/industrial/` record, one per study, with their own `README.md`,
`RESULTS.md` and figures.
