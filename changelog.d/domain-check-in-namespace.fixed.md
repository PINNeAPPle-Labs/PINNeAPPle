`pp.domain.check` now exists. Phase 02's acceptance criterion says the namespace exposes "`Interface` + `check`", and it
only exposed `Interface`: the check that closes a set of interfaces — an interface naming a subdomain the problem does
not declare is a typo that would surface much later as a missing coupling — lived in `pinneapple_core.interfaces` and
was unreachable from the name the criterion promises. Found while writing the phase-02 usage template, which had to
import from the core module instead.

Two stale numbers in `docs/program/status.json` corrected against a measurement taken today: the model registry holds
108 architectures in **16** families (the phase-13 note said 15), and the dataset reader handles **11 of 11** named
formats now that `netCDF4` is installed (phase 10 said 10 of 11).
