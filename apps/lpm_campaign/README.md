# LPM Campaign (Studio app)

The Large Physics Model campaign on one screen: every design space with the held-out error it measured against the
constant field, the queue of jobs that runs them one at a time, the stage-1 refinement rounds and the outside corpora
the models were scored on. It also puts the next job in the queue from the browser.

    uvicorn apps.lpm_campaign.lpm_campaign.api:app --port 8137      # from the repository root
    LPM_CAMPAIGN_DIR=~/lpm-campaign uvicorn ...                     # which campaign it reads

| route | what it answers |
|---|---|
| `GET /` | the panel's page (the same one `python -m benchmarks.lpm_monitor` serves) |
| `GET /state.json` | the whole campaign as the files describe it, polled by the page every 2 s |
| `GET /api/family/{name}` | one family's card, its refinement round and its figures |
| `GET /figure/{family}/{file}` | one figure, out of that family's `model/figures` |
| `POST /api/queue` | add a job `{title, command[], cwd?, depends_on?, id?}` to the campaign's queue |
| `GET /health` | liveness, and which directory the app is reading |

The reading is **not** reimplemented here: `benchmarks.lpm_monitor` reads the campaign's files and this app serves
that, so the browser and the terminal cannot disagree. What the app adds is the queue's write side — and only that:
`python -m benchmarks.lpm_queue` is what runs the jobs, because it holds the lock and waits for the campaign to
finish. Two things follow, and both are deliberate:

* a job enqueued here runs when the runner reaches it, not when the request returns;
* anyone who can reach `POST /api/queue` can queue **any** command for the runner's user. That is why the app is
  behind `LPM_USER`/`LPM_PASSWORD` (see `apps/_shared/README.md`) and why it exists on a machine that runs the
  campaign, not on the internet.

The app only reads `LPM_CAMPAIGN_DIR` and the directories below it: a path outside it is refused rather than
rendered.
