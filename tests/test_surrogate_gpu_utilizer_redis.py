"""Opt-in Linux integration with a private Redis, HTTP API and two real CPU workers."""

import asyncio
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

from pinneapple_neural.surrogate_interface import Surrogate
from tests._surrogate_gpu_worker import GRID, MODEL, prepare, register

pytestmark = pytest.mark.skipif(
    os.getenv("PINNEAPPLE_TEST_GPU_UTILIZER") != "1",
    reason="opt in with PINNEAPPLE_TEST_GPU_UTILIZER=1 on Linux with redis-server",
)


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def _wait(check, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.08)
    raise TimeoutError(check.__name__)


def _run_agents(root, redis_url):
    from gpu_utilizer import GPUUtilizer

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    repo = Path(__file__).resolve().parents[1]
    env = dict(
        PATH=os.environ["PATH"],
        PYTHONPATH=os.pathsep.join(map(str, (repo, repo / "src"))),
        HOME=str(root),
        API_KEY=secrets.token_hex(24),
        ADMIN_API_KEY=secrets.token_hex(24),
        REDIS_URL=redis_url,
        GPU_UTIL_URL=url,
        HANDLER_MODULES='["tests._surrogate_gpu_worker"]',
        PINNEAPPLE_TEST_CHECKPOINTS=str(root),
        AUTO_SCALING="false",
        MAX_WORKERS="1",
        PLACEMENT_MODE="local",
        CANCELLATION_GRACE_PERIOD="30",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NO_PROXY="*",
    )
    cli = [sys.executable, "-c", "from gpu_utilizer.cli import main; main()"]
    with ExitStack() as stack:

        def start(name, *args, pause="0"):
            with (root / f"{name}.log").open("w") as log:
                proc = subprocess.Popen(
                    cli + list(args),
                    cwd=root,
                    env=dict(env, PAUSE_FIT=pause),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            stack.callback(_stop, proc)
            return proc

        api = start(
            "api", "serve", "--api-only", "--no-grpc", "--host", "127.0.0.1", "--port", str(port)
        )

        def healthy():
            assert api.poll() is None, "API exited, see api.log"
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as response:
                    return response.status == 200
            except OSError:
                return False

        _wait(healthy)
        # The GPU IDs are logical queue slots. This recipe builds CPU tensors exclusively.
        for name, slot, pause in [("alpha", "0", "1"), ("beta", "1", "0")]:
            start(
                name, "agent", "--gpu-ids", slot, "--agent-id", name, "--queues", name, pause=pause
            )

        with GPUUtilizer(url, api_key=env["API_KEY"]) as client:
            handler = register(root)
            assert handler.__name__ == "fit"
            fit = handler.using(client)
            for seed in (42, 7, 123):
                _exercise(root, fit, seed)


def _exercise(root, fit, seed):
    import fcntl

    spec = {"id": f"trial-{seed}", "seed": seed, "epochs": 12}
    path = root / f"trial-{seed}.pt"
    reference = fit.delay(dict(spec, id=f"control-{seed}"), queue="beta")
    first = fit.delay(spec, queue="alpha")

    def progress_visible():
        info = first.info()
        assert info["status"] not in {"failed", "cancelled", "completed"}, info.get("error")
        return (info.get("progress") or 0) == pytest.approx(5 / 12)

    _wait(progress_visible, timeout=165)
    assert first.cancel()

    def released():
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    _wait(released, timeout=35)
    partial = torch.load(path, weights_only=True, map_location="cpu")
    assert partial["job_id"] == first.job_id
    assert partial["epoch"] == 5 and "score" not in partial
    second = fit.delay(spec, queue="beta")
    result = second.get(timeout=190)
    baseline = reference.get(timeout=190)
    assert first.info()["status"] == "cancelled"
    assert result["epochs_run"] == 7 and baseline["epochs_run"] == 12
    actual = torch.load(path, weights_only=True, map_location="cpu")
    expected = torch.load(root / f"control-{seed}.pt", weights_only=True, map_location="cpu")
    assert actual["job_id"] == second.job_id != first.job_id
    assert actual["worker_id"] != partial["worker_id"]
    assert actual["history"][:5] == partial["history"]
    assert actual["score"] == baseline["score"] == result["score"]
    for field in ("model", "adam", "scheduler", "history", "torch_rng", "python_rng"):
        torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)

    def predict(state):
        surrogate = Surrogate.build("fno2d", representation=GRID, **MODEL)
        surrogate.model.load_state_dict(state["model"])
        surrogate.model.eval()
        with torch.no_grad():
            return surrogate.predict(prepare(seed)["validate"][0])

    prediction = predict(actual)
    assert prediction.numel() == 128
    assert torch.equal(prediction, predict(expected))
    before = path.read_bytes()
    duplicate = fit.delay(spec, queue="alpha").get(timeout=180)
    assert duplicate == {"score": result["score"], "epochs_run": 0, "cached": True}
    assert path.read_bytes() == before


def test_resume_on_another_worker(tmp_path, monkeypatch):
    from gpu_utilizer.local_redis import temporary_redis

    assert sys.platform == "linux" and shutil.which("redis-server")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    async def run():
        async with temporary_redis() as redis_url:
            await asyncio.to_thread(_run_agents, tmp_path, redis_url)

    asyncio.run(run())
