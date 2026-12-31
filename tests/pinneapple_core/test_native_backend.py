"""The native backend: one C ABI, the NumPy reference as the definition, and a refusal for every lie.

What is asserted here, and why each one is the test that matters:

* the C kernels and the NumPy reference compute the **same numbers** — a native layer whose "faster" path
  disagrees with the reference is a bug factory, so the comparison is element by element, not a statistic;
* the answer is **right**, not only self-consistent: the Jacobi sweep is run against a manufactured solution
  and lands on the discretisation's own error, not on zero and not on a solver artefact;
* a library built for another ABI, or one that kept the operation names and changed their meaning, is
  **refused by name** instead of called;
* a machine without a compiler, or a run with ``PINNEAPPLE_NATIVE=0``, gets the reference **and the reason**,
  so no result is ever attributed to a backend that did not run;
* the calls C refuses (unstable step, omega out of range, wrong output size) come back as a sentence with the
  limit in it.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from pinneapple_core.native import (
    ABI_VERSION,
    AbiVersionMismatch,
    NativeKernels,
    clear_cache,
    load,
    status,
)
from pinneapple_core.native import (
    build as build_module,
)
from pinneapple_core.native.abi import NativeCallError, UnknownOperation, check_specs
from pinneapple_core.native.kernels import (
    heat_step_2d_reference,
    jacobi_2d_reference,
    laplacian_2d_reference,
)

pytest.importorskip("numpy")

needs_compiler = pytest.mark.skipif(
    build_module.compiler() is None, reason="no C compiler on this machine: the native backend cannot be built here"
)


@pytest.fixture()
def library():
    """The library this machine builds, or a skip with the reason the compiler was not there."""
    try:
        path = build_module.build()
    except Exception as exc:  # CompilerNotFound or BuildFailed
        pytest.skip(f"native backend unavailable: {exc}")
    loaded = load(path)
    assert loaded is not None
    return loaded


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    """Every test builds into (and loads from) its own cache, so the environment of one case cannot leak."""
    monkeypatch.setenv("PINNEAPPLE_NATIVE_CACHE", str(tmp_path / "cache"))
    clear_cache()
    yield
    clear_cache()


def grid(n: int = 33) -> tuple:
    """The unit square and the manufactured solution ``u = sin(pi x) sin(pi y)`` of ``-laplacian(u) = f``."""
    x = np.linspace(0.0, 1.0, n)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    exact = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    return exact, 2.0 * np.pi ** 2 * exact, 1.0 / (n - 1)


# -- the protocol -----------------------------------------------------------------------------------------


@needs_compiler
def test_the_library_reports_the_abi_this_loader_speaks(library):
    assert library.abi_version == ABI_VERSION
    assert library.build.strip(), "the library must say which compiler built it"


@needs_compiler
def test_the_advertised_signatures_are_the_ones_the_loader_expects(library):
    assert check_specs(library.served) is None, "the C listing and the Python specs have drifted apart"
    assert library.ops() == ["heat_step_2d", "jacobi_2d", "laplacian_2d"]


@needs_compiler
def test_the_build_is_cached_by_the_fingerprint_of_what_it_compiles(library):
    first = build_module.build()
    assert build_module.build() == first, "a second call must reuse the build instead of compiling again"
    manifest = first.parent / "build.json"
    assert manifest.exists()
    assert str(first) in manifest.read_text(encoding="utf-8")


# -- the kernels agree, element by element ----------------------------------------------------------------


@needs_compiler
@pytest.mark.parametrize("n", [9, 33, 65])
def test_laplacian_agrees_with_the_reference(library, n):
    u, _, h = grid(n)
    native = library.call("laplacian_2d", [u], (n, n, h), u.size).reshape(u.shape)
    reference = laplacian_2d_reference(u, h)
    assert np.max(np.abs(native - reference)) <= 1e-14
    assert np.max(np.abs(native - reference)) == 0.0  # measured: the same expression in the same order


@needs_compiler
def test_heat_step_agrees_with_the_reference(library):
    u, _, _ = grid(33)
    native = library.call("heat_step_2d", [u], (33, 33, 1.0, 1e-5, 50), u.size).reshape(u.shape)
    reference = heat_step_2d_reference(u, 1.0, 1e-5, 50)
    assert np.max(np.abs(native - reference)) <= 1e-12


@needs_compiler
@pytest.mark.parametrize("omega", [1.0, 2.0 / 3.0])
def test_jacobi_agrees_with_the_reference(library, omega):
    _, f, h = grid(33)
    # 400 sweeps is enough to exercise every code path: this test asks whether the two agree, and the one that
    # asks whether they are *right* runs long enough to converge.
    native = library.call("jacobi_2d", [np.zeros((33, 33)), f], (33, 33, h, 400, omega), 33 * 33)
    reference = jacobi_2d_reference(np.zeros((33, 33)), f, h, 400, omega)
    assert np.max(np.abs(native.reshape(33, 33) - reference)) <= 1e-12


@needs_compiler
def test_the_native_jacobi_lands_on_the_discretisation_error_not_on_zero():
    """The right answer, not just an agreeing one: the five-point stencil's own truncation error is
    ``pi^2 h^2 / 12`` for this manufactured solution, and that is where both backends land."""
    n = 33
    exact, f, h = grid(n)
    for backend in (NativeKernels(), NativeKernels(force_reference=True)):
        u = backend.jacobi_2d(np.zeros((n, n)), f, h=h, steps=4000, omega=1.0)
        error = float(np.max(np.abs(u - exact)))
        expected = float(np.pi ** 2 * h ** 2 / 12.0)
        assert error == pytest.approx(expected, rel=0.05), (
            f"{backend.backend}: measured {error:.3e}, the truncation estimate is {expected:.3e}"
        )


@needs_compiler
def test_the_heat_step_follows_the_analytic_decay_of_the_first_mode():
    """``u_t = laplacian(u)`` decays ``sin(pi x) sin(pi y)`` as ``exp(-2 pi^2 t)``; the difference is the
    explicit scheme's own truncation, so it shrinks with dt."""
    n = 33
    exact, _, _ = grid(n)
    alpha, dt, steps = 1.0, 1e-5, 50
    reference = heat_step_2d_reference(exact, alpha, dt, steps)
    analytic = exact * np.exp(-2.0 * np.pi ** 2 * alpha * dt * steps)
    error = float(np.max(np.abs(reference - analytic)))
    assert 0.0 < error < 1e-4, f"measured {error:.3e} against exp(-2 pi^2 t)"


# -- the refusals -----------------------------------------------------------------------------------------


def _compile(tmp_path, source: str) -> str:
    """Compile a C library in the test's own directory, or skip when this machine has no compiler."""
    compiler = build_module.compiler()
    if compiler is None:
        pytest.skip("no C compiler on this machine")
    path = tmp_path / ("libfake.dylib" if sys.platform == "darwin" else "libfake.so")
    result = subprocess.run(
        [compiler, "-O0", "-fPIC", "-shared", "-std=c11", "-o", str(path), "-x", "c", "-"],
        input=source, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    return str(path)


FAKE_C = r"""
#include <stdint.h>
#include <string.h>
const char *pp_build(void) { return "fake backend built by a test"; }
int32_t pp_ops(char *buf, int32_t cap, int32_t *needed) {
    (void)buf; (void)cap;
    if (needed) *needed = 1;
    return 0;
}
int32_t pp_call(const char *op, const double *const *in, const int64_t *sizes, int32_t n_in,
                const double *params, int32_t n_params, double *out, int64_t out_cap,
                int64_t *out_size, char *err, int32_t err_cap) {
    (void)op; (void)in; (void)sizes; (void)n_in; (void)params; (void)n_params; (void)out; (void)out_cap;
    (void)out_size; (void)err; (void)err_cap;
    return 0;
}
"""


def _abi_version_function(version: int) -> str:
    return "int32_t pp_abi_version(void) { return " + str(version) + "; }\n"


def test_a_library_built_for_another_abi_is_refused(tmp_path):
    source = "#include <stdint.h>\n" + _abi_version_function(ABI_VERSION + 1) + FAKE_C
    path = _compile(tmp_path, source)
    with pytest.raises(AbiVersionMismatch) as excinfo:
        load(path)
    assert excinfo.value.found == ABI_VERSION + 1
    assert str(ABI_VERSION) in str(excinfo.value)


def test_a_library_that_renamed_its_operations_is_refused(tmp_path):
    """The ABI version matches, so only the listing can catch this: the names survived, the meaning did not."""
    source = (
        "#include <stdint.h>\n#include <string.h>\n"
        + _abi_version_function(ABI_VERSION)
        + r"""
const char *pp_build(void) { return "renamed"; }
int32_t pp_ops(char *buf, int32_t cap, int32_t *needed) {
    const char *listing = "laplacian_2d\t(u[nx*ny]; nx, ny) -> lap\n"
                          "heat_step_2d\t(u[nx*ny]; nx, ny) -> lap\n"
                          "jacobi_2d\t(u[nx*ny]; nx, ny) -> lap\n";
    int32_t n = (int32_t)strlen(listing) + 1;
    if (needed) *needed = n;
    if (!buf || cap <= 0) return -3;
    memcpy(buf, listing, (size_t)(n < cap ? n : cap));
    buf[(n < cap ? n : cap) - 1] = 0;
    return 0;
}
int32_t pp_call(const char *op, const double *const *in, const int64_t *sizes, int32_t n_in,
                const double *params, int32_t n_params, double *out, int64_t out_cap,
                int64_t *out_size, char *err, int32_t err_cap) {
    (void)op; (void)in; (void)sizes; (void)n_in; (void)params; (void)n_params; (void)out; (void)out_cap;
    (void)out_size; (void)err; (void)err_cap;
    return 0;
}
"""
    )
    path = _compile(tmp_path, source)
    with pytest.raises(NativeCallError) as excinfo:
        load(path)
    assert "signatures disagree" in str(excinfo.value)


@needs_compiler
def test_an_output_buffer_that_is_too_small_is_refused_by_the_library(library):
    u, _, h = grid(9)
    with pytest.raises(NativeCallError) as excinfo:
        library.call("laplacian_2d", [u], (9, 9, h), out_size=5)
    assert "out is smaller than nx*ny" in str(excinfo.value)


@needs_compiler
def test_an_operation_the_library_does_not_serve_is_named(library):
    with pytest.raises(UnknownOperation) as excinfo:
        library.call("solve_everything", [np.zeros((3, 3))], (), 9)
    assert "solve_everything" in str(excinfo.value)


@needs_compiler
def test_the_library_refuses_a_grid_that_is_not_whole(library):
    u = np.zeros((9, 9))
    with pytest.raises(NativeCallError) as excinfo:
        library.call("laplacian_2d", [u], (9.5, 9, 0.1), u.size)
    assert "must be an integer" in str(excinfo.value)


def test_an_unstable_step_is_refused_with_the_limit_in_the_message():
    u = np.zeros((33, 33))
    with pytest.raises(ValueError) as excinfo:
        heat_step_2d_reference(u, alpha=1.0, dt=1.0, steps=1)
    assert "limit" in str(excinfo.value) and "unstable" in str(excinfo.value)


def test_omega_above_one_is_refused_because_damped_jacobi_diverges_there():
    """Measured before it was a check: omega = 1.9 on a 33 x 33 grid overflowed to inf in 2000 sweeps."""
    u = np.zeros((33, 33))
    with pytest.raises(ValueError) as excinfo:
        jacobi_2d_reference(u, u, h=1.0 / 32, steps=10, omega=1.9)
    assert "(0, 1]" in str(excinfo.value)


# -- the honest fallback ----------------------------------------------------------------------------------


def test_without_a_compiler_the_reference_runs_and_says_why(monkeypatch):
    monkeypatch.setattr(build_module, "compiler", lambda: None)
    monkeypatch.delenv("PINNEAPPLE_NATIVE_LIBRARY", raising=False)
    kernels = NativeKernels()
    assert kernels.backend == "reference:numpy"
    reason = kernels.describe()["reason"]
    assert "no C compiler" in reason

    exact, f, h = grid(33)
    u = kernels.jacobi_2d(np.zeros((33, 33)), f, h=h, steps=200, omega=1.0)
    assert np.all(np.isfinite(u))
    assert np.max(np.abs(u - jacobi_2d_reference(np.zeros((33, 33)), f, h=h, steps=200, omega=1.0))) == 0.0


def test_the_opt_out_variable_turns_the_native_backend_off(monkeypatch, library):
    """Even with a library already built and loaded, PINNEAPPLE_NATIVE=0 means the reference runs."""
    monkeypatch.setenv("PINNEAPPLE_NATIVE", "0")
    clear_cache()
    assert status()["available"] is False
    assert "PINNEAPPLE_NATIVE=0" in status()["reason"]
    kernels = NativeKernels()
    assert kernels.backend == "reference:numpy"


@needs_compiler
def test_the_status_dictionary_says_where_the_library_is():
    info = status()
    assert info["available"] is True
    assert info["compiler"] and info["library"]
    assert info["library"].endswith((".dylib", ".so", ".dll"))


@needs_compiler
def test_the_dispatcher_reports_the_backend_that_produced_the_number(library):
    native = NativeKernels(library=library)
    reference = NativeKernels(force_reference=True)
    assert native.backend.startswith("native:")
    assert reference.backend == "reference:numpy"
    assert native.is_native and not reference.is_native
    exact, _, h = grid(17)
    assert np.allclose(native.laplacian_2d(exact, h), reference.laplacian_2d(exact, h), atol=1e-14)


def test_a_non_contiguous_or_float32_input_is_made_safe_before_crossing_the_boundary(library):
    """The classic silent corruption: C reads the buffer row-major whatever the stride says."""
    n = 17
    base, _, h = grid(n)
    transposed = np.asfortranarray(base).T  # same values, different layout
    native = NativeKernels(library=library).laplacian_2d(transposed, h)
    reference = laplacian_2d_reference(np.ascontiguousarray(transposed), h)
    assert np.max(np.abs(native - reference)) == 0.0

    float32 = base.astype(np.float32)
    native32 = NativeKernels(library=library).laplacian_2d(float32, h)
    assert np.max(np.abs(native32 - laplacian_2d_reference(float32, h))) == 0.0


def test_the_loader_returns_none_instead_of_raising_when_it_cannot_build(monkeypatch):
    monkeypatch.setattr(build_module, "compiler", lambda: None)
    monkeypatch.delenv("PINNEAPPLE_NATIVE_LIBRARY", raising=False)
    monkeypatch.delenv("PINNEAPPLE_NATIVE", raising=False)
    clear_cache()
    assert load() is None
    from pinneapple_core.native.loader import last_reason

    assert "no C compiler" in last_reason()


def test_cache_root_and_library_name_follow_platform_conventions(monkeypatch, tmp_path):
    monkeypatch.delenv("PINNEAPPLE_NATIVE_CACHE", raising=False)
    monkeypatch.setattr(build_module.sys, "platform", "linux")
    monkeypatch.setattr(build_module.os, "name", "posix")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert build_module.cache_root() == tmp_path / "xdg" / "pinneapple" / "native"
    assert build_module.library_name() == "libpinneapple_native.so"

    monkeypatch.setattr(build_module.sys, "platform", "darwin")
    assert build_module.library_name() == "libpinneapple_native.dylib"

    monkeypatch.setattr(build_module.sys, "platform", "win32")
    assert build_module.library_name() == "libpinneapple_native.dll"


@needs_compiler
def test_status_reports_compiler_version():
    info = status()
    assert isinstance(info["compiler_version"], str) and info["compiler_version"]


def test_status_reports_none_compiler_version_without_compiler(monkeypatch):
    monkeypatch.setattr(build_module, "compiler", lambda: None)
    monkeypatch.delenv("PINNEAPPLE_NATIVE_LIBRARY", raising=False)
    monkeypatch.delenv("PINNEAPPLE_NATIVE", raising=False)
    info = status()
    assert info["compiler"] is None
    assert info["compiler_version"] is None


@needs_compiler
def test_benchmark_report_records_cpu_model_and_compiler_version(library):
    import benchmarks.native_backend as bench

    report = bench.run(sizes=(9,), reps=1)
    assert isinstance(report["machine"]["cpu_model"], str) and report["machine"]["cpu_model"]
    assert isinstance(report["machine"]["architecture"], str) and report["machine"]["architecture"]
    assert report["status"]["compiler_version"] == report["native"]["compiler_version"]
    assert isinstance(report["native"]["compiler_version"], str) and report["native"]["compiler_version"]

    markdown = bench.to_markdown(report)
    if report["machine"]["cpu_model"] != "unknown":
        assert report["machine"]["cpu_model"] in markdown
    else:
        assert f"CPU unknown (arch: {report['machine']['architecture']})" in markdown
    assert f"Binary compiler: `{report['native']['compiler_version']}`" in markdown
    assert f"Host compiler: `{report['status']['compiler_version']}`" in markdown


@needs_compiler
def test_benchmark_override_without_manifest_does_not_infer_host_compiler(library, tmp_path, monkeypatch):
    import shutil

    import benchmarks.native_backend as bench

    override_dir = tmp_path / "override_no_manifest"
    override_dir.mkdir()
    copied_lib = override_dir / library.path.name
    shutil.copy2(library.path, copied_lib)

    monkeypatch.setenv("PINNEAPPLE_NATIVE_LIBRARY", str(copied_lib))
    monkeypatch.setattr(build_module, "compiler", lambda: "/usr/bin/host-candidate")
    monkeypatch.setattr(build_module, "_compiler_version", lambda cc: "host-candidate (Fake) 99.0")
    clear_cache()

    report = bench.run(sizes=(9,), reps=1)
    assert report["status"]["compiler_version"] == "host-candidate (Fake) 99.0"
    assert report["native"]["compiler_version"] == "unknown"

    markdown = bench.to_markdown(report)
    assert "Binary compiler: `unknown`" in markdown
    assert "Host compiler: `host-candidate (Fake) 99.0`" in markdown
    assert "Binary compiler: `host-candidate (Fake) 99.0`" not in markdown


@needs_compiler
def test_benchmark_preserves_manifest_when_host_compiler_contradicts_build(library, tmp_path, monkeypatch):
    import json
    import shutil

    import benchmarks.native_backend as bench

    override_dir = tmp_path / "override_with_manifest"
    override_dir.mkdir()
    copied_lib = override_dir / library.path.name
    shutil.copy2(library.path, copied_lib)
    (override_dir / "build.json").write_text(
        json.dumps({"library": copied_lib.name, "compiler_version": "gcc (Verified Binary) 14.2.0"}),
        encoding="utf-8",
    )

    monkeypatch.setenv("PINNEAPPLE_NATIVE_LIBRARY", str(copied_lib))
    monkeypatch.setattr(build_module, "compiler", lambda: "/usr/bin/clang")
    monkeypatch.setattr(build_module, "_compiler_version", lambda cc: "clang (Host) 18.1.0")
    clear_cache()

    report = bench.run(sizes=(9,), reps=1)
    assert report["native"]["compiler_version"] == "gcc (Verified Binary) 14.2.0"
    assert report["status"]["compiler_version"] == "clang (Host) 18.1.0"

    markdown = bench.to_markdown(report)
    assert "Binary compiler: `gcc (Verified Binary) 14.2.0`" in markdown
    assert "Host compiler: `clang (Host) 18.1.0`" in markdown


@needs_compiler
@pytest.mark.parametrize(
    "raw_manifest",
    [
        b"[]",
        b"null",
        b'"not-an-object"',
        b'{"compiler_version": 123}',
        b'{"compiler_version": "   "}',
        b"{not valid json",
        b"\xff\xfe\xfd",
    ],
)
def test_benchmark_handles_malformed_or_non_utf8_build_manifest(library, tmp_path, raw_manifest):
    import shutil

    import benchmarks.native_backend as bench

    override_dir = tmp_path / "bad_manifest"
    override_dir.mkdir()
    copied_lib = override_dir / library.path.name
    shutil.copy2(library.path, copied_lib)
    (override_dir / "build.json").write_bytes(raw_manifest)

    native_info = {"native": True, "library": str(copied_lib), "build": "test"}
    assert bench._native_compiler_version(native_info) == "unknown"


def test_benchmark_distinguishes_architecture_fallback_from_cpu_model(monkeypatch):
    import benchmarks.native_backend as bench

    monkeypatch.setattr(bench, "_read_proc_cpuinfo", lambda: "")
    monkeypatch.setattr(bench.platform, "processor", lambda: "x86_64")
    monkeypatch.setattr(bench.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(bench.sys, "platform", "linux")
    assert bench._detect_cpu_model() == "unknown"

    report = {
        "machine": {
            "platform": "Linux-x86_64",
            "processor": "x86_64",
            "architecture": "x86_64",
            "cpu_model": bench._detect_cpu_model(),
            "python": "3.14.0",
            "numpy": "2.0.0",
        },
        "native": {"native": True, "library": "lib.so", "build": "cc", "compiler_version": "unknown"},
        "status": {"available": True, "compiler_version": "host-cc 1.0"},
        "reps": 1,
        "heat_steps": 50,
        "jacobi_steps": 200,
        "rows": [],
    }
    markdown = bench.to_markdown(report)
    assert "CPU unknown (arch: x86_64)" in markdown
    assert "Binary compiler: `unknown`" in markdown


def test_benchmark_module_avoids_pinneapple_tools_initializer():
    code = (
        "import sys, benchmarks.native_backend as nb; "
        "assert 'pinneapple_tools' not in sys.modules; "
        "assert isinstance(nb._detect_cpu_model(), str)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@needs_compiler
@pytest.mark.parametrize("use_override", [False, True])
def test_benchmark_disabled_report_is_reference_only_even_with_host_compiler(
    library, monkeypatch, tmp_path, use_override
):
    import json

    import benchmarks.native_backend as bench

    monkeypatch.setenv("PINNEAPPLE_NATIVE", "0")
    monkeypatch.delenv("PINNEAPPLE_NATIVE_LIBRARY", raising=False)
    if use_override:
        monkeypatch.setenv("PINNEAPPLE_NATIVE_LIBRARY", str(library.path))
    clear_cache()
    monkeypatch.setattr(bench, "OUT", tmp_path)
    assert bench.main(["--sizes", "9", "--reps", "1"]) == 0
    report = json.loads((tmp_path / "native_backend.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "native_backend.md").read_text(encoding="utf-8")
    assert report["status"]["compiler_version"]
    assert report["status"]["available"] is False
    assert report["native"]["native"] is False
    assert "PINNEAPPLE_NATIVE=0" in report["native"]["reason"]
    assert all("native_ms" not in row and "speedup" not in row for row in report["rows"])
    assert "**Native backend not available:** PINNEAPPLE_NATIVE=0" in markdown
    assert "The table below is the reference alone; there is no speedup to report." in markdown
    assert f"Host compiler: `{report['status']['compiler_version']}`" in markdown
    assert "Binary compiler:" not in markdown
    assert "No native timings were taken." in markdown
    assert "the two backends timed back to back" not in markdown


@needs_compiler
@pytest.mark.parametrize("manifest_library", [None, 123, "", "  ", "wrong.so", "missing"])
def test_benchmark_cli_rejects_unbound_override_manifest(library, tmp_path, monkeypatch, manifest_library):
    import json
    import shutil

    import benchmarks.native_backend as bench

    override_dir = tmp_path / "override"
    override_dir.mkdir()
    copied_lib = override_dir / library.path.name
    shutil.copy2(library.path, copied_lib)
    manifest = {"compiler_version": "OTHER-CC"}
    if manifest_library != "missing":
        manifest["library"] = manifest_library
    (override_dir / "build.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv("PINNEAPPLE_NATIVE_LIBRARY", str(copied_lib))
    monkeypatch.setattr(build_module, "compiler", lambda: "/usr/bin/host-candidate")
    monkeypatch.setattr(build_module, "_compiler_version", lambda cc: "host-candidate (Fake) 99.0")
    monkeypatch.setattr(bench, "OUT", tmp_path)
    clear_cache()
    assert bench.main(["--sizes", "9", "--reps", "1"]) == 0
    report = json.loads((tmp_path / "native_backend.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "native_backend.md").read_text(encoding="utf-8")
    assert report["native"]["native"] is True
    assert report["native"]["compiler_version"] == "unknown"
    assert "externally supplied library" in report["status"]["reason"]
    assert "built with" not in report["status"]["reason"]
    assert "Binary compiler: `unknown`" in markdown
    assert "Host compiler: `host-candidate (Fake) 99.0`" in markdown
    assert "OTHER-CC" not in markdown
    assert all(row["max_abs_difference"] == 0 for row in report["rows"])


def test_missing_external_override_status_does_not_claim_build_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("PINNEAPPLE_NATIVE_LIBRARY", str(tmp_path / "absent.so"))
    monkeypatch.delenv("PINNEAPPLE_NATIVE", raising=False)
    info = status()
    assert info["available"] is False
    assert info["library"] is None
    assert "externally supplied library not found" in info["reason"]
    assert "did not build" not in info["reason"]
