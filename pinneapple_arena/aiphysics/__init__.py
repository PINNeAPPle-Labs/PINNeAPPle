"""aiphysics.org: the problems the platform scores, the archive it accepts, and the plugin it runs.

AIPhysics.org is the NAFEMS-led benchmark platform for AI models of engineering simulation: the training data is
public, the holdout cases are not, and the score is produced by an automatic job on the platform's own hardware. A
submission is one compressed archive (at most 1 GB) with a ``submission.json`` in either of two layouts -- an exported
training job, or a *bring your own model* plugin exposing one ``AIPhysicsModel`` subclass.

This package holds the three things that are checkable before an upload:

``problems``   the accepted ``benchmarkId``s with the design inputs, nodal fields and scalars each one scores, read
               from the platform's published instruction file and submission guide (both disagree on some names; the
               disagreements are kept, not resolved by guessing);
``archive``    a check of a packed archive against the contract -- wrong id, wrong layout, a plugin without exactly
               one model, an excluded directory, an architecture the export layout does not accept -- and a
               deterministic ``.tar.gz`` writer;
``plugin``     a scaffold that writes ``submission.json`` and the plugin with this benchmark's names already in
               place, leaving only the loader to the submitter;
``mixingtank`` the one problem the platform routes through the plugin layout: the training export read as arrays, a
               POD-ROM registered on its (proportion, time) grid, the guards the instruction file asks of a POD-ROM,
               and the platform's two published metrics;
``watch``      the six published pages re-read against the registry and against ``contract_snapshot.json``, so the
               transcription cannot go stale without saying so.

    from pinneapple_arena.aiphysics import BENCHMARKS, check_archive, write_scaffold

    BENCHMARKS["mixingtank-scenario-holdout"].fields      # ('density',) -> written as 'density_pred'
    write_scaffold("submission/", "airfrans-scarce", display_name="mgn-v1", architecture="MeshGraphNet")
    check_archive("submission.tar.gz")                     # ArchiveReport: .ok, .errors, .warnings, .as_dict()

Nothing here scores a model, runs the platform's evaluator, or promises an archive will be accepted: the Submit wizard
is the authority, and the numbers that matter are the ones it publishes. Command line:
``python -m pinneapple_arena.aiphysics list``.
"""
from __future__ import annotations

from .archive import (
    ARCHIVE_SUFFIXES,
    CONTRACT_DATE,
    EXCLUDED,
    ArchiveReport,
    Issue,
    check_archive,
    pack_directory,
    sha256_file,
)
from .plugin import TEMPLATE_MARKER, Scaffold, accepted_architectures, write_scaffold
from .problems import (
    ARCHITECTURES,
    ARCHIVE_LIMIT_BYTES,
    BENCHMARKS,
    PLATFORM,
    REJECTED,
    SOURCES,
    Benchmark,
    Input,
    accepted_ids,
    get,
    name_conflicts,
    problem_ids,
    problems,
)

__all__ = [
    "ARCHITECTURES", "ARCHIVE_LIMIT_BYTES", "ARCHIVE_SUFFIXES", "BENCHMARKS", "CONTRACT_DATE", "EXCLUDED",
    "ArchiveReport", "Benchmark", "Input", "Issue", "PLATFORM", "REJECTED", "SOURCES", "Scaffold",
    "TEMPLATE_MARKER", "accepted_architectures", "accepted_ids", "check_archive", "get", "name_conflicts",
    "pack_directory", "problem_ids", "problems", "sha256_file", "write_scaffold",
]
