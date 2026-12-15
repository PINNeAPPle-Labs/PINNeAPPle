"""One place a calculation runs: this interpreter, this machine's shell, or a host across ssh.

Why this exists
---------------
The library had the pieces and no name for them. ``pinneapple_core.distributed`` spreads *items* over local
processes; ``pinneapple_tools.compute_backends`` chooses the *array engine*; ``DDPPINNTrainer`` spreads one job over
GPUs. None of them answers the question a user actually asks before a long run: **on which machine does this
execute, is it available, and did the framework quietly put it somewhere else when it was not?**

The rule is the one the rest of the library keeps: a backend that is not there is *declared*, never downgraded. So
:meth:`Compute.select` refuses an unavailable target and names the reason it measured, and no code path here falls
back silently. The one deliberate substitution -- ``ssh`` down, run on ``shell`` -- is not offered at all; the
caller makes it, in its own words.

What a remote job is
--------------------
A job does **not** ship code. It names an importable function (``module`` + ``qualname``) and JSON arguments, and
the remote resolves the same function from its own installed library. Two things follow, and both are the point:

* a module digest travels with the job, and a remote whose copy of the module differs is refused rather than
  answering from a different implementation -- the failure mode of shipping a model and a solver separately;
* arguments and results are JSON, so nothing is unpickled on the receiving side. An ssh host that unpickles
  whatever it is sent is a remote code execution endpoint by construction.

Anything that does not fit those two constraints is refused with the reason, not coerced.

    >>> from pinneapple_tools.remote import Compute
    >>> compute = Compute.select("local")
    >>> compute.run(len, [1, 2, 3])
    3

``probe_all()`` lists every target with what it measured::
"""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "Target",
    "Compute",
    "Limits",
    "RemoteError",
    "BackendUnavailable",
    "JobRefused",
    "probe_all",
    "worker_report",
    "KINDS",
]

#: The transports this module knows. ``local`` runs in the calling interpreter; ``shell`` and ``ssh`` both send the
#: same bootstrap to a fresh interpreter, the second one over the network.
KINDS = ("local", "shell", "ssh")

#: How long a probe may take before the target is declared unavailable. A host that does not answer in five seconds
#: is unreachable for the purpose of starting a run, whatever it would do later.
PROBE_TIMEOUT = 5.0


class RemoteError(RuntimeError):
    """The job ran somewhere and failed there, or the answer could not be read back."""


class BackendUnavailable(RuntimeError):
    """The target was asked for and is not there. Never caught here: the caller decides, and says so."""


class JobRefused(ValueError):
    """The job cannot be expressed as a remote job, so it is refused before anything is submitted."""


# ── targets ────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Target:
    """A place a job can run, and the honest answer about whether it is there right now.

    ``kind`` is one of :data:`KINDS`. ``ssh`` targets carry the host and an optional user; ``shell`` and ``ssh``
    carry the interpreter to use on the far side, which must be able to import this library.
    """

    kind: str = "local"
    host: str = ""
    user: str = ""
    python: str = ""
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}; got {self.kind!r}")
        if self.kind == "ssh" and not self.host:
            raise ValueError("an ssh target needs a host")
        if self.kind in ("shell", "ssh") and not self.python:
            object.__setattr__(self, "python", self.options.get("python") or sys.executable)

    @property
    def name(self) -> str:
        if self.kind == "ssh":
            return f"ssh://{self.user + '@' if self.user else ''}{self.host}"
        return self.kind

    @classmethod
    def parse(cls, spec: str, **options: Any) -> Target:
        """``"local"``, ``"shell"`` or ``"ssh://user@host"``."""
        if spec in ("local", "shell"):
            return cls(kind=spec, options=options)
        if spec.startswith("ssh://"):
            rest = spec[len("ssh://"):]
            user, _, host = rest.rpartition("@")
            if not host:
                raise ValueError(f"{spec!r} has no host")
            return cls(kind="ssh", host=host, user=user, options=options)
        raise ValueError(f"{spec!r} is not a target; use local, shell or ssh://[user@]host")

    # ── availability ────────────────────────────────────────────────────────────────────────────────
    def probe(self, timeout: float = PROBE_TIMEOUT) -> tuple[bool, str]:
        """Measure whether this target can start a job, and say why not if it cannot.

        The answer is measured every time rather than cached: a host that was reachable at import time and is not
        reachable at submission time is exactly the case a cached answer gets wrong.
        """
        if self.kind == "local":
            return True, "the calling interpreter"
        if self.kind == "shell":
            if not Path(self.python).exists() and shutil.which(self.python) is None:
                return False, f"the interpreter {self.python!r} is not on this machine"
            return True, f"{self.python} available locally"
        if shutil.which("ssh") is None:
            return False, "no ssh client on this machine"
        command = self._ssh_command() + ["true"]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return False, f"ssh to {self.host} did not answer within {timeout:g}s"
        except OSError as exc:                     # ssh missing between the check and the run, permissions, ...
            return False, f"ssh could not be started: {exc}"
        if done.returncode != 0:
            reason = (done.stderr or done.stdout or "").strip().splitlines()
            return False, f"ssh to {self.host} failed ({reason[-1] if reason else f'exit {done.returncode}'})"
        return True, f"ssh to {self.host} answered"

    @property
    def available(self) -> bool:
        return self.probe()[0]

    def require(self) -> None:
        ok, reason = self.probe()
        if not ok:
            raise BackendUnavailable(
                f"{self.name} is not available: {reason}. Nothing was submitted and nothing was moved to another "
                "target -- choose one of the available targets explicitly if that is what you want"
            )

    # ── execution ──────────────────────────────────────────────────────────────────────────────────
    def _ssh_command(self) -> list[str]:
        destination = f"{self.user}@{self.host}" if self.user else self.host
        command = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                   "-o", f"ConnectTimeout={int(self.options.get('connect_timeout', PROBE_TIMEOUT))}", destination]
        command.extend(self.options.get("ssh_args", []))
        return command

    def execute(self, payload: str, *, timeout: float | None, env: dict[str, str] | None = None) -> str:
        """Send the encoded job to a fresh interpreter on this target and return its stdout.

        ``local`` never reaches here: it runs in-process, where there is nothing to encode.
        """
        if self.kind == "shell":
            command = [self.python, "-", payload]
        elif self.kind == "ssh":
            command = self._ssh_command() + [self.python, "-", payload]
        else:
            raise ValueError(f"{self.kind!r} does not encode jobs; it runs in-process")
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False,
                                  env={**os.environ, **(env or {})}, input=_BOOTSTRAP)
        except subprocess.TimeoutExpired as exc:
            raise RemoteError(
                f"{self.name} did not finish within the {timeout:g}s limit it was given; the job was stopped, and "
                "its state on the far side is whatever it left behind"
            ) from exc
        if done.returncode != 0 and not done.stdout.strip():
            raise RemoteError(f"{self.name} exited {done.returncode} without an answer: {(done.stderr or '').strip()}")
        return done.stdout

    # ── description ────────────────────────────────────────────────────────────────────────────────
    def describe(self) -> dict[str, Any]:
        ok, reason = self.probe()
        return {"target": self.name, "kind": self.kind, "available": ok, "reason": reason,
                "python": self.python or sys.executable,
                "enforces": Limits().enforced_by(self.kind)}


def worker_report(delay: float = 0.0) -> dict[str, Any]:
    """Where a job actually ran: host, pid, interpreter and working directory.

    Importable by name, JSON in and JSON out, so it is the first thing to send to a target whose answer you do not
    trust yet -- and because ``delay`` is a real sleep, it is also the job that proves a wall-clock limit is enforced
    rather than declared.
    """
    import socket
    import time as _time

    if delay:
        _time.sleep(float(delay))
    return {"host": socket.gethostname(), "pid": os.getpid(), "python": sys.version.split()[0],
            "executable": sys.executable, "cwd": os.getcwd()}


def probe_all() -> list[dict[str, Any]]:
    """Every target this module knows about, with what the probe measured. The first entry is this machine."""
    return [Target("local").describe(), Target("shell").describe(),
            Target("ssh", host=os.environ.get("PINNEAPPLE_SSH_HOST") or "127.0.0.1",
                   user=os.environ.get("PINNEAPPLE_SSH_USER", "")).describe()]


# ── limits ─────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Limits:
    """What a run is allowed to use, and what of that the target actually enforces.

    ``wall_seconds`` is enforced everywhere a job leaves the calling process, because it is the process that is
    stopped. ``cpus`` and ``memory_mb`` are *declared*: ``local`` runs in the caller's interpreter and cannot honour
    them, and saying so is the only alternative to pretending.
    """

    wall_seconds: float | None = None
    cpus: int | None = None
    memory_mb: int | None = None

    def enforced_by(self, kind: str) -> dict[str, bool]:
        leaving = kind in ("shell", "ssh")
        return {"wall_seconds": leaving and self.wall_seconds is not None,
                "cpus": False, "memory_mb": False}

    def check(self, kind: str, elapsed: float) -> None:
        if self.wall_seconds is not None and elapsed > self.wall_seconds:
            raise RemoteError(f"the job took {elapsed:.1f}s and the limit was {self.wall_seconds:g}s")


# ── the facade ─────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Compute:
    """A chosen target plus the one route a job takes to it.

    Build it with :meth:`select`, which measures first: constructing a ``Compute`` around an unavailable target is
    allowed (a caller may want to describe it) and running on one is not.
    """

    target: Target
    limits: Limits = field(default_factory=Limits)
    history: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def select(cls, spec: str | Target, *, limits: Limits | None = None, **options: Any) -> Compute:
        """Choose a target by name **and check it is there**, so a run never silently lands somewhere else."""
        target = spec if isinstance(spec, Target) else Target.parse(spec, **options)
        target.require()
        return cls(target=target, limits=limits or Limits())

    # ── one job ────────────────────────────────────────────────────────────────────────────────────
    def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute ``fn(*args, **kwargs)`` on the target and return what it returned.

        On ``local`` that is a call. On ``shell`` and ``ssh`` the function is *named*, not shipped: see the module
        docstring for why, and :class:`JobRefused` for what cannot be sent.
        """
        self.target.require()
        started = time.perf_counter()
        if self.target.kind == "local":
            result = fn(*args, **kwargs)
            self._record(fn, started, "ok")
            self.limits.check(self.target.kind, time.perf_counter() - started)
            return result
        payload = _encode_job(fn, args, kwargs)
        stdout = self.target.execute(payload, timeout=self.limits.wall_seconds)
        result = _decode_answer(stdout, self.target.name)
        self._record(fn, started, "ok")
        return result

    def run_many(self, fn: Any, items: Any) -> dict[str, Any]:
        """Run ``fn`` once per item on the target, in order, and report per item rather than only a total.

        Sequential on purpose: a remote host has its own scheduler, and a client that opens one channel per item
        is the client that gets rate-limited or refused. ``pinneapple_core.distributed`` is the tool for spreading
        items over *local* processes.
        """
        items = list(items)
        results: list[Any] = []
        errors: list[dict[str, Any]] = []
        started = time.perf_counter()
        for index, item in enumerate(items):
            try:
                results.append(self.run(fn, *item) if isinstance(item, (tuple, list)) else self.run(fn, item))
            except RemoteError as exc:
                errors.append({"index": index, "error": str(exc)})
                results.append(None)
        return {"target": self.target.name, "results": results, "errors": errors,
                "elapsed_seconds": time.perf_counter() - started, "items": len(items)}

    # ── bookkeeping ────────────────────────────────────────────────────────────────────────────────
    def _record(self, fn: Any, started: float, status: str) -> None:
        self.history.append({"function": _name_of(fn), "target": self.target.name, "status": status,
                             "seconds": time.perf_counter() - started})

    def describe(self) -> dict[str, Any]:
        described = self.target.describe()
        # the target does not know the limits this run was given, so it would answer for the defaults
        described["enforces"] = self.limits.enforced_by(self.target.kind)
        described.update({"jobs_run": len(self.history), "limits": self.limits.__dict__})
        return described

    def __repr__(self) -> str:
        return f"Compute({self.target.name})"


# ── the encoded job ────────────────────────────────────────────────────────────────────────────────────────
def _name_of(fn: Any) -> str:
    module = getattr(fn, "__module__", "")
    qualname = getattr(fn, "__qualname__", getattr(fn, "__name__", repr(fn)))
    return f"{module}.{qualname}" if module else str(qualname)


def _encode_job(fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """The job as JSON: the function by name, its arguments, and the digest of the module it comes from."""
    module = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if not module or not qualname or "<locals>" in qualname or inspect.isbuiltin(fn):
        # a lambda, a closure, a bound method of an instance, a builtin: none of them can be named on the far side,
        # and shipping code instead is the thing this module refuses to do
        raise JobRefused(
            f"{_name_of(fn)!r} cannot be sent to another interpreter: it has to be importable by module and name "
            "(a function defined at the top level of a module), not a lambda, a closure or a builtin"
        )
    try:
        body = json.dumps({"args": list(args), "kwargs": dict(kwargs)})
    except (TypeError, ValueError) as exc:
        raise JobRefused(
            f"the arguments of {module}.{qualname} are not JSON: {exc}. A remote job carries JSON and nothing else, "
            "so nothing is unpickled on the receiving side; convert the payload or run the job with target='local'"
        ) from exc
    encoded = json.loads(body)
    return base64.b64encode(json.dumps({
        "module": module,
        "qualname": qualname,
        "digest": _module_digest(module),
        "args": encoded["args"],
        "kwargs": encoded["kwargs"],
    }).encode()).decode()


def _module_digest(module: str) -> str:
    """SHA-256 of the module's file, or an empty string when it has none (a namespace package, a C extension)."""
    try:
        import importlib

        path = getattr(importlib.import_module(module), "__file__", None)
    except Exception:
        return ""
    if not path or not Path(path).exists():
        return ""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _decode_answer(stdout: str, target: str) -> Any:
    """Read the answer, refusing a silent empty one: a remote that printed nothing did not succeed."""
    line = stdout.strip().splitlines()[-1] if stdout.strip() else ""
    if not line:
        raise RemoteError(f"{target} returned nothing; a job that produced no answer is not a job that succeeded")
    try:
        answer = json.loads(line)
    except json.JSONDecodeError as exc:
        raise RemoteError(f"{target} returned something that is not the answer of this protocol: {line[:200]!r}") from exc
    if not answer.get("ok"):
        raise RemoteError(f"{target} failed in {answer.get('where', 'the job')}: {answer.get('error')}\n"
                          f"{answer.get('traceback', '')}".strip())
    return answer.get("result")


#: The far side of a job. Deliberately small: it resolves a named function, calls it with JSON arguments, and
#: answers in JSON. The digest check is what makes a version skew between the two sides a refusal instead of a
#: number that looks like an answer.
_BOOTSTRAP = r'''
import base64, hashlib, importlib, json, sys, traceback

payload = json.loads(base64.b64decode(sys.argv[1]))
answer = {"ok": False}
try:
    module = importlib.import_module(payload["module"])
    path = getattr(module, "__file__", None)
    if payload["digest"] and path:
        with open(path, "rb") as handle:
            here = hashlib.sha256(handle.read()).hexdigest()
        if here != payload["digest"]:
            raise RuntimeError(
                "this host has a different %s (%s) from the one that submitted the job; the two would answer "
                "different questions under the same name" % (payload["module"], here[:12]))
    fn = module
    for part in payload["qualname"].split("."):
        fn = getattr(fn, part)
    result = fn(*payload["args"], **payload["kwargs"])
    json.dumps(result)          # refuse to send back something the caller cannot read
    answer = {"ok": True, "result": result, "where": payload["module"]}
except Exception as exc:
    answer = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
              "traceback": traceback.format_exc(),
              "where": payload.get("module", "the bootstrap")}
sys.stdout.write(json.dumps(answer) + "\n")
'''
