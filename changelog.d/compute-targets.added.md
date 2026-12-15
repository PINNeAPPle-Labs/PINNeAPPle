The library had the pieces of distributed execution and no name for the question a user asks before a long run: *on
which machine does this execute, is it there, and did something move it when it was not?* `pinneapple_core.distributed`
spreads items over local processes, `compute_backends` chooses the array engine, `DDPPINNTrainer` spreads one job over
GPUs — none of them answers it.

`pinneapple_tools.remote` does, with three targets: `local` (the calling interpreter), `shell` (a fresh interpreter on
this machine) and `ssh://[user@]host`. `Compute.select("ssh://cfd")` **measures** the target and raises
`BackendUnavailable` with the reason it measured; no code path here moves a job somewhere else and calls it success.
The probe runs at submission, not at import: a host that answered this morning and not now is exactly the case a cached
answer gets wrong.

A remote job does not ship code. It names an importable function (module + qualname) with JSON arguments, and the far
side resolves the same function from its own installation, so nothing is unpickled on a host that would then be a
remote-code-execution endpoint by construction. The job carries the SHA-256 of the module file and the remote refuses
when its copy differs — a version skew has to be a refusal, not a plausible number under the same name.

`Limits(wall_seconds=...)` is enforced wherever the job leaves the calling process (the subprocess is what gets
stopped); `cpus` and `memory_mb` are *declared*, and `Limits.enforced_by(kind)` says so instead of implying otherwise.

All of it is on `pp.compute`, next to the array-engine switch, which is a different question.
