### LS-DYNA joins the external solver contract

`pinneapple_simulation/external_solvers/lsdyna.py` reads LS-DYNA's own output — the `nodout`/`glstat`/`rcforc`
keyword blocks — and answers the same six questions as the other ten backends (`check_environment`, `prepare`,
`run`, `status`, `results`, `cancel`). The environment verdict reports the licence requirement as part of the
check rather than as a failure at start.

Nothing here was run against a licensed LS-DYNA installation: the backend prepares the case, reads the files it
can parse and says what it cannot verify, the same way the Elmer and MOOSE backends do.
