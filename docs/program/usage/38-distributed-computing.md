# 38 — Distributed computing

`pp.compute` (`pinneapple_tools.remote`) answers one question — which machine a job runs on — and answers it by
measuring first: `local`, `shell`, `ssh://host`, each with a probe and a reason, and `Compute.select` raises on an
unavailable target instead of quietly running somewhere else. Separately, `pp.compute.get_backend`/`set_backend` pick
the array engine (PyTorch, JAX, Warp); choosing a machine says nothing about the engine inside the job.

## Template

```python
import os

import pinneapple as pp
from pinneapple_tools.remote import worker_report

local = pp.compute.Compute.select("local")
print(local.run(worker_report)["pid"] == os.getpid(), "|", local.describe()["reason"])

try:
    pp.compute.Compute.select("ssh://127.0.0.1", connect_timeout=2)
except pp.compute.BackendUnavailable as exc:
    print("refused:", exc)
```

**What to expect.** `True | the calling interpreter` — on `local` the job is a call in this process. The second half
needs no ssh server to be worth reading: it is the refusal this machine actually measures, `ssh://127.0.0.1 is not
available: ssh to 127.0.0.1 failed (ssh: connect to host 127.0.0.1 port 22: Connection refused). Nothing was submitted
and nothing was moved to another target …`. On a machine with Remote Login on, the same probe answers `True` and the
job runs across the hop.

The remote route names an importable function and carries JSON only — a builtin such as `len` is refused with `cannot
be sent to another interpreter`, and the far side checks the module digest so a version skew comes back as a refusal.
`shell` is the target that exercises that route end to end here, because it needs nothing but this machine's own
interpreter; an `ssh://host` job would take the same payload, bootstrap and digest check across a hop, which needs a
host with an ssh server (this machine has none, as the probe above shows).

```python
import os

import pinneapple as pp
from pinneapple_tools.remote import worker_report

# a shell job pays an interpreter import before it does any work, so the wall-clock limit is set for that, not for
# the job: at 5 s the two runs below are stopped mid-import on a loaded machine, which is the next paragraph's lesson
shell = pp.compute.Compute.select("shell", limits=pp.compute.Limits(wall_seconds=180.0))
report = shell.run_many(worker_report, [(0.0,), (0.0,)])
print(report["items"], report["errors"], all(row["pid"] != os.getpid() for row in report["results"]))
print(shell.describe()["enforces"])

tight = pp.compute.Compute.select("shell", limits=pp.compute.Limits(wall_seconds=0.5))
try:
    tight.run(worker_report, 5.0)
except pp.compute.RemoteError as exc:
    print("stopped:", str(exc).splitlines()[0])
```

**What to expect.** `2 [] True` — one process per item, in input order, reported per item rather than as a total. The
limits say what is enforced where: `{'wall_seconds': True, 'cpus': False, 'memory_mb': False}` on `shell`, all three
`False` on `local`. The last line is the wall clock doing its work: `stopped: shell did not finish within the 0.5s
limit it was given; the job was stopped, and its state on the far side is whatever it left behind`. `cpus` and
`memory_mb` are declared and not enforced on either target here, and `describe()` says so rather than implying a
bound.

## Where it lives

- `pinneapple_tools/remote.py` — `Target` (`local`|`shell`|`ssh://[user@]host`, `probe`, `require`, `parse`),
  `Compute` (`select`, `run`, `run_many`, `describe`), `Limits.enforced_by`, `probe_all`, `worker_report`,
  `BackendUnavailable`, `JobRefused`, `RemoteError`.
- `pinneapple/compute.py` — the namespace, plus the array-engine switch (`get_backend`, `set_backend`).
- `pinneapple_core/distributed` — spreading items over local processes, which is a different tool from this one.
- Tests: `tests/test_remote_compute.py` (21), `tests/test_namespace_facades.py`
  (`test_the_compute_namespace_does_not_pretend_a_backend_is_installed`).
