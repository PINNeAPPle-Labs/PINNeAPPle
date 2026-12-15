# Field Surrogate Lab

A folder of simulations in, a trained surrogate measured on the cases it never saw — and checked by the VeriPhysics
gates — out. The browser face of `pinneapple_arena.fieldbench`.

```bash
uvicorn field_lab.api:app --port 8186        # from apps/field_lab
# then open http://localhost:8186
```

The page walks the three steps of an experiment:

1. **The dataset** — point at a folder that carries a `dataset.json` (the open dataset description,
   [`docs/guides/open_surrogate_experiments.md`](../../docs/guides/open_surrogate_experiments.md)) and press
   *Check*: the manifest, or every problem that keeps it from being a run, one per line. A `dataset.json` sent on its
   own is read as a description — its cases name files that live next to it, so those come back as *missing files*.
2. **The experiment** — pick the architectures (the same table the CLI lists, the reference operator framework's rows included), the epoch
   cap, the wall-clock budget per model, the seeds and the accuracy tolerance. Every architecture is trained on the
   same data under the same budget and scored on the test split; a row that cannot run says why instead of vanishing.
3. **The result and the verification** — the leaderboard, then the accuracy gate of `pinneapple_veriphysics` per output
   field, on the prediction the run saved for the model that came first. A gate that could not be asked shows as *not
   assessed*, never as passed, and the run's `report.md` is shown exactly as it was written to disk.

A run takes minutes on a CPU, so it happens in a background thread and the page polls `GET /api/status`; a second
`POST /api/run` gets a 409 while one is running.

## Routes

| route | what it does |
| --- | --- |
| `GET /health` | liveness, no login |
| `GET /api/meta` | the architecture table, the defaults, the open FluidsBench datasets |
| `POST /api/validate` | `?path=<folder>` or a `file=` upload → the manifest, or the problems |
| `POST /api/run` | `{path, architectures, epochs, seeds, budget_seconds, tolerance, max_nodes}` → 202 |
| `GET /api/status` | the run: status, stage, progress, and the whole result when it is done |
| `GET /api/report` | the markdown report the run wrote, from disk |

## Environment

| variable | default | what |
| --- | --- | --- |
| `FLAB_DATA_DIR` | `apps/field_lab/_out` | where runs are written |
| `FLAB_EPOCHS`, `FLAB_BUDGET_S` | 40, 90 | the budget the page offers |
| `FLAB_USER`, `FLAB_PASSWORD_HASH` | — | HTTP Basic login on everything except `/health` |
| `FLAB_RATE_LIMIT`, `FLAB_MAX_BODY_MB`, `FLAB_AUDIT_LOG`, … | see `apps/_shared/README.md` | the security of every app |

The run's own output is `config.json`, `metrics.json`, `leaderboard.md`, `report.md` and `predictions.npz` in
`<FLAB_DATA_DIR>/run-<timestamp>/` — the same files the command line writes (`python -m pinneapple_arena.fieldbench run`).

Docker, from the repository root:

```bash
docker build -f apps/field_lab/Dockerfile -t field-lab .
docker run -p 8186:8186 -v "$PWD/data:/data" -e FLAB_DATA_DIR=/data field-lab
```

`tests/test_app_field_lab.py` is the smoke test: the description, the upload, one real run and its gates.
