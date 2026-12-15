"""The OpenMP conflict guard: what it counts, what it refuses, what it waves through.

The measurements behind the rule are in ``pinneapple_core/runtime_env.py``
(torch's bundled libomp plus a wheel's own segfaults the interpreter; two
wheel runtimes on the same machine fit normally).
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from pinneapple_core import runtime_env

TORCH_ROOT = "/opt/homebrew/lib/python3.11/site-packages/torch"
OH_TORCH = f"{TORCH_ROOT}/lib/libomp.dylib"
OH_BREW = "/opt/homebrew/Cellar/libomp/22.1.8/lib/libomp.dylib"
OH_SKLEARN = "/opt/homebrew/lib/python3.11/site-packages/sklearn/.dylibs/libomp.dylib"
OTHER_TORCH = "/fake/site-packages/torch/__init__.py"


@pytest.fixture
def images(monkeypatch):
    """Replace the platform image list with whatever a test asks for."""
    def _set(paths):
        monkeypatch.setattr(runtime_env, "loaded_libraries", lambda pattern=None: list(paths))
    return _set


@pytest.fixture
def torch_loaded(monkeypatch):
    """torch imported from the installation the runtime path belongs to."""
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__file__=f"{TORCH_ROOT}/__init__.py"))


@pytest.fixture
def torch_elsewhere(monkeypatch):
    """torch imported, but from somewhere that ships none of these runtimes."""
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__file__=OTHER_TORCH))


@pytest.fixture
def torch_absent(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)


@pytest.fixture
def darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")


def test_two_paths_to_the_same_runtime_count_once(monkeypatch, tmp_path):
    real = tmp_path / "libomp.dylib"
    real.write_bytes(b"")
    link = tmp_path / "libomp-link.dylib"
    link.symlink_to(real)
    monkeypatch.setattr(runtime_env, "loaded_libraries", lambda pattern=None: [str(real), str(link)])
    assert runtime_env.openmp_runtimes() == [str(real)]


def test_only_openmp_images_are_counted(images):
    images(["/usr/lib/libSystem.B.dylib", OH_SKLEARN, "/usr/lib/libc++.1.dylib"])
    assert runtime_env.openmp_runtimes() == [OH_SKLEARN]


def test_the_other_openmp_families_are_recognised(images):
    images(["/usr/lib/libgomp.so.1", "/opt/intel/lib/libiomp5.dylib", "/x/libompd.dylib"])
    assert len(runtime_env.openmp_runtimes()) == 3


def test_a_file_that_merely_mentions_omp_is_not_a_runtime(images):
    images(["/opt/homebrew/lib/libomp_settings.txt", "/usr/lib/libcomplex.dylib"])
    assert runtime_env.openmp_runtimes() == []


def test_loaded_libraries_filters_case_insensitively(monkeypatch, darwin):
    monkeypatch.setattr(runtime_env, "_darwin_images", lambda: ["/A/libTorch.dylib", "/b/libc.dylib"])
    assert runtime_env.loaded_libraries("torch") == ["/A/libTorch.dylib"]


def test_loaded_libraries_says_nothing_on_an_unknown_platform(monkeypatch):
    monkeypatch.setattr(runtime_env.sys, "platform", "win32")
    assert runtime_env.loaded_libraries() == []


def test_linux_images_come_from_proc_self_maps(tmp_path):
    maps = tmp_path / "maps"
    maps.write_text(
        "7f00-7f01 r-xp 00000000 00:00 0  /usr/lib/libgomp.so.1\n"
        "7f02-7f03 r-xp 00000000 00:00 0  /usr/lib/libgomp.so.1\n"
        "7f04-7f05 rw-p 00000000 00:00 0  [heap]\n"
    )
    assert runtime_env._linux_shared_objects(str(maps)) == ["/usr/lib/libgomp.so.1"]


def test_an_unreadable_linux_maps_file_is_an_empty_answer(tmp_path):
    assert runtime_env._linux_shared_objects(str(tmp_path / "absent")) == []


def test_one_runtime_is_never_a_conflict(images, torch_loaded, darwin):
    images([OH_TORCH])
    runtime_env.check_openmp("a fit")


def test_torch_runtime_with_a_second_one_is_refused(images, torch_loaded, darwin):
    images([OH_TORCH, OH_BREW])
    with pytest.raises(runtime_env.OpenMPConflict) as caught:
        runtime_env.check_openmp("the xgboost fit")
    assert caught.value.runtimes == [OH_TORCH, OH_BREW]
    assert caught.value.context == "the xgboost fit"


def test_torchs_runtime_arriving_second_is_not_a_conflict(images, torch_loaded, darwin):
    """Measured: a booster imported before torch fits normally, twice over."""
    images([OH_BREW, OH_TORCH])
    runtime_env.check_openmp("the xgboost fit")


def test_two_runtimes_without_torchs_own_are_waved_through(images, torch_elsewhere, darwin):
    """Measured: sklearn's libomp next to the Homebrew one fits normally."""
    images([OH_SKLEARN, OH_BREW])
    runtime_env.check_openmp("the xgboost fit")


def test_without_torch_imported_nothing_is_refused(images, torch_absent, darwin):
    images([OH_TORCH, OH_BREW, "/opt/other/libiomp5.dylib"])
    runtime_env.check_openmp("a fit")


def test_other_platforms_are_not_guarded(images, torch_loaded, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    images([OH_TORCH, OH_BREW])
    runtime_env.check_openmp("the xgboost fit")


def test_the_message_says_what_is_loaded_and_what_to_do():
    error = runtime_env.OpenMPConflict([OH_TORCH, OH_BREW], "the xgboost fit")
    text = str(error)
    assert "the xgboost fit" in text
    assert OH_TORCH in text and OH_BREW in text
    assert "2 OpenMP runtimes" in text
    assert "OMP_NUM_THREADS=1" in text


def test_the_default_subject_names_the_module_when_no_context_is_given():
    assert "this call" in str(runtime_env.OpenMPConflict([OH_TORCH, OH_BREW]))


def test_this_machine_reports_the_runtimes_it_actually_holds():
    """Not a rule, a reading: paths must exist, since they come from the loader."""
    import os

    for path in runtime_env.openmp_runtimes():
        assert os.path.exists(path), path
