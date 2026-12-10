# PINNeAPPle Hull Studio

A ship-resistance case built in conversation, solved, and reported with its verification parecer.

You describe the hull and the condition -- *"resistência de um casco Wigley a Fr 0,27, quero ver a onda"* -- and the
conversation fills what it can, asks for the smallest thing still missing (the hull, the Froude number, the route, how
much mesh), and shows the plan it would run. Say "executar" and it runs; the page that comes back carries the pressure
and the friction on the hull, the wave pattern, the resistance history, the 3-D scene, and the **parecer** of
`pinneapple_veriphysics`: what the evidence supports and what it does not.

What it does not do is replace CFD. It runs it, and it says what the result is worth -- a run whose resistance has not
settled is marked as such wherever its number appears.

![the three panes](../../docs/hull_studio/hull_studio.png)

## The two routes

| route | solver | what it resolves | time per case |
| --- | --- | --- | --- |
| reference | `interFoam`, VOF free surface, k-omega SST | pressure, friction, wave pattern, wave resistance | hours |
| screening | `simpleFoam`, the hull mirrored at the waterline | pressure, friction, form factor (1 + k) | minutes |

The screening route is the one a surrogate campaign can afford to fill: it gives up the free surface, so it carries no
wave resistance, and it is the generator of the training set. The reference route is what the surrogate is *checked*
against. The conversation can ask for either or both.

## Start

```bash
pip install -e ".[cfd]"
python -m uvicorn hull_studio.api:app --port 8155     # from apps/hull_studio
```

Then open <http://127.0.0.1:8155>. With no OpenFOAM on the machine (or with `HULLSTUDIO_LIVE` unset) the app runs in
**replay** mode: it shows a recorded run instead of solving, so the interface can be demonstrated anywhere.

A recorded run is produced by the example, which needs no solver either -- it reads a finished case and writes the
page:

```bash
HULL_RUN=~/pin-runs/wigley-long HULL_OUT=~/pin-runs/hull-studio \
python examples/end_to_end/hull_resistance/02_studio_pipeline.py

HULLSTUDIO_REPLAY=~/pin-runs/hull-studio python -m uvicorn hull_studio.api:app --port 8155
```

## API

| endpoint | what it does |
| --- | --- |
| `POST /v1/chat` | the whole transcript in, the answer and the slots out (stateless: the transcript is the session) |
| `POST /v1/run` | queue the case the conversation built; returns a job id |
| `GET /api/jobs/{id}` | status, progress, the result with the URLs of the three panes |
| `GET /api/meta` | the variables, their bounds, the routes and the meshes |
| `GET /runs/{job}/…` | the artefacts of a run: `dashboard.html`, `scene/scene.html`, `veriphysics.html` |

## Environment

All optional; the shared app settings (login, rate limits, metering) are in
[`apps/_shared/README.md`](../_shared/README.md).

| variable | meaning |
| --- | --- |
| `HULLSTUDIO_LIVE=1` | allow solving here (default: replay only) |
| `HULLSTUDIO_REPLAY` | folder of a recorded pipeline run to show |
| `HULLSTUDIO_PROCS` | cores per run (default 8) |
| `HULLSTUDIO_FREE_RUNS` | free runs per caller and month (default 10) |
| `HULLSTUDIO_MAX_JOBS` | concurrent runs (default 1: a run owns the cores) |

## What is in the box, and what is not

* The chat reader is deterministic: labels, units and keywords, in Portuguese and English. An LLM can be put in front
  of it to pull numbers out of prose, but the slots it produces are the same ones `pinneapple_autolab.domains.ship.design`
  takes, and it never decides the case.
* The page is `pinneapple_autolab.domains.ship_report.render_dashboard`: the same page comes out of the example, the
  app and a campaign run.
* The 3-D view is the library's studio scene (three.js in the browser, the same `.glb` in Blender).
* Not here: the surrogate training (see `examples/end_to_end/hull_resistance/01_cfd_campaign.py` and
  `docs/guides/hull_resistance_surrogate.md`), and a settled reference run -- the current one still swings, which the
  parecer reports as a failure rather than hiding.
