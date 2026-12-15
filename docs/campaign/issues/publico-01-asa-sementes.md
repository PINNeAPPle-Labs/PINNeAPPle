## What this is

The wing family (`pp_shift_wing`, a commercial physics-AI platform SHIFT-Wing corpus) has a training curve measured at five lengths. The
last point overturned the working hypothesis, and the seed spread at 1,200 epochs is the one number still missing.

| epochs | 150 | 300 | 600 | 1,200 | 2,400 |
|---|---|---|---|---|---|
| held-out relative L2 | 0.604 | 0.473 | 0.368 | **0.299** | 0.318 |
| train loss | 0.0062 | — | 0.0010 | 4.1e-4 | 1.3e-4 |

The error falls until 1,200 epochs and then rises, while the training loss keeps falling: the model starts
memorising somewhere between 600 and 2,400 epochs. So the recipe for this family is 1,200 epochs, not more.

## Why it needs a run

Each of those points is a single seed. A 6 % relative difference between 1,200 and 2,400 could be the minimum of
the curve or it could be initialisation luck. Three seeds at 1,200 decide which:

- spread small (order 0.005) -> 0.299 is the real minimum, the recipe closes, and the item leaves the queue;
- spread around 0.02 -> both points sit at the same level and the path is regularisation, not epoch budget (the
  split already declares the held-out as the validation set read by the refinement round, so early stopping is
  available).

## How to run it

The chain is data now, in `benchmarks/lpm_cadeia.py`, not a throwaway script:

```bash
python -m benchmarks.lpm_cadeia --lista                        # what can run, what is blocked, and why
python -m benchmarks.lpm_cadeia --de wing_padrao --destacar ~/lpm-campaign/retomada.log
```

Three seeds, ~9 h on this machine (measured: 1,200 epochs at ~2.5 s/epoch when uncontended, 8.9 s/epoch under
memory pressure). The card is only written at the end of the three and there is no on-disk checkpoint, so an
interrupted run leaves nothing — that is what happened on 2026-11-30 at 09:00, when the machine was needed and the
run was stopped.

## Done when

The card carries `repetitions.seeds = [0, 1, 2]`, `repetitions.sd`, and the decision above is recorded in
`benchmarks/lpm_fila.py` (item 6) with the number — either the recipe closes at 1,200 epochs or the path becomes
regularisation.

## Context

State of the whole campaign, including what is blocked and why: `docs/campaign/retomada.md`. The curve itself and
the falsified floor extrapolation are in `docs/campaign/estado-da-noite.md`.
