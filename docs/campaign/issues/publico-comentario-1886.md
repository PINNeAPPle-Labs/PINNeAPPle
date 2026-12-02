## The measured curve

Five lengths of the same recipe, single seed each:

| epochs | 150 | 300 | 600 | 1,200 | 2,400 |
|---|---|---|---|---|---|
| held-out relative L2 | 0.604 | 0.473 | 0.368 | 0.299 | 0.318 |
| p90 | — | — | — | 0.329 | 0.399 |
| train loss | 0.0062 | — | 0.0010 | 4.1e-4 | 1.3e-4 |

## What it answers, and what it does not

The question this issue asks — is the family limited by data or by its settings — has a measured answer for the
wing: **by its settings**, at least in the direction of the epoch budget. Error and training loss fall together up to
1,200 epochs (that is learning), and then the error rises while the training loss keeps falling (that is memorising).
So the limit is where the model starts fitting the 67 training designs instead of the physics, and the setting that
fixes it is not "more epochs" but the stopping point.

Two things I had written before this point are wrong and are corrected here rather than left standing:

- "it memorised at 600 epochs" — false: at 600 the held-out error was still falling;
- "the curve converges to a floor of 0.166 and more training will not reach 0.15" — also false: the floor
  extrapolated from the first four points predicted 0.248 for 2,400 epochs and the measurement gave 0.318.

The remaining unknown is the seed spread at 1,200: one seed per point means a 6 % relative gap could be the minimum or
could be initialisation luck. Three seeds at 1,200 are queued; the command is in
`benchmarks/lpm_cadeia.py` and the item is tracked in a separate issue.

## For the other 2-D families

The same curve has not been measured for the car or the reservoir, and the car gave the opposite result: 400 and
1,200 epochs both land at 0.20, with the training loss flat at 0.009 in both. So "more epochs" is not one answer for
the campaign — it is a per-family measurement, which is what this issue was asking for in the first place.
