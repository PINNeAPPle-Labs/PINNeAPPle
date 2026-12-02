## What this is

Six 3-D families sit in the queue with no case built, plus the missile family that borrows the aircraft's mesh. This
issue is the umbrella: one entry per family, each with what it proves and what it costs. The first conversion is the
one that defines the extractor; the other five repeat what it teaches.

| # | family | proves | machine cost | state |
|---|---|---|---|---|
| 10 | `pp_wing3d` 3-D wing | that the 3-D path works end to end; the other five copy it | 4 h | no extractor yet |
| 11 | `pp_pump` | head-versus-flow curve, the check a hydraulic machine is hired for | 5 h | blocked by 10 |
| 12 | `pp_coldplate` | two materials at once; the battery is one of their nine models | 4 h | blocked by 10 |
| 13 | `pp_marine` | hardest geometry of the six; verification is measured tank resistance | 5 h | blocked by 10 |
| 14 | `pp_aircraft` | full aircraft; its mesh and verification case are lent to the missile | 7 h | blocked by 10 |
| 15 | `pp_carcrash` | explicit dynamics — the most expensive and the least like the others | 10 h | blocked by 10 |
| 16 | `pp_missile` | the missile family itself | 8 h | blocked by 14 |

## Why it is one issue and not seven

None of the six can be launched today, and for the same reason: the 3-D extractor does not exist yet. Opening seven
issues would put seven items in a backlog that all say "not startable" — the queue already says that, with the reason,
in `benchmarks/lpm_cadeia.py`. This closes when item 10 lands and the other five become runnable in sequence.

## How to check where it stands

```bash
python -m benchmarks.lpm_cadeia --lista
```

Each row shows either the launchable command or the blocker. When the extractor exists, item 10 gains its `argv` and
the others unblock one after another.

## Done when

`python -m benchmarks.lpm_cadeia --lista` shows the six conversions as launchable, each has run, and each family card
carries the split, the OOD reference and the held-out error measured against its own verification formula.

## Context

`docs/campaign/retomada.md` for the whole campaign state; `docs/campaign/lpm-fila.md` for the queue with the reason
each item sits where it does.
