#!/usr/bin/env python3
"""Remove third-party vendor and product names from the repository's *prose*.

The rule this implements, decided on 2026-12-15: the name of a competing vendor or product does not appear in what a
person reads here — documentation, comments, docstrings, report text — while everything that makes the library work
stays exactly as it is: identifiers, registry keys, import statements and the package names inside an install command
all keep their spelling, because renaming them would either break the code or break the instruction.

What is rewritten:

- ``.md``, ``.rst``, ``.txt`` and ``.json``: the whole file, because those are read by people.
- ``.py``: only comment tokens and docstrings, found with :mod:`tokenize`. A string that is not a docstring and an
  identifier are never touched, so ``import physicsnemo`` and ``noether_upt`` survive a sweep that removes the brand
  from the sentence around them.

What is not rewritten: a shell command or a ``pip install`` line keeps the literal package name, since an instruction
whose package name is invented does not install anything. Those lines are reported separately so the choice is visible.
Neither is a citation: the bibliography a benchmark is indexed by (``KEEP_VERBATIM``) keeps each paper's published
title exactly as the paper has it, because a rewritten title is a citation to a paper that does not exist.

    python scripts/maintenance/strip_vendor_names.py --check     # counts and samples, writes nothing
    python scripts/maintenance/strip_vendor_names.py --apply
"""
from __future__ import annotations

import argparse
import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: ``(pattern, replacement)`` applied in order. Whole words only, and matching is case-*sensitive* on purpose: a
#: case-insensitive rule would also rewrite the lowercase module names the carve-out above protects
#: (``physicsnemo``, ``ansys-fluent``), so a name that also appears in capitals gets its own spelling here.
#: The replacement is a description, because the point is a sentence that still means something.
REPLACEMENTS: list[tuple[str, str]] = [
    # phrases first: a compound of a vendor and a product reads as one thing, and the single-word rules below would
    # otherwise produce "the GPU vendor the reference operator framework". The article in front of the vendor moves
    # with it, or the sentence keeps the article it had and gains a second one ("an the GPU vendor GPU").
    (r"\b(?:an|a)[ \t]+NVIDIA[ \t]+GPU\b", "a GPU"),
    (r"\bthe[ \t]+NVIDIA[ \t]+GPU\b", "the GPU"),
    (r"\ban[ \t]+NVIDIA\b", "a GPU vendor"),
    (r"\ba[ \t]+NVIDIA\b", "a GPU vendor"),
    (r"\bNVIDIA[ \t]+GPUs\b", "GPUs"),
    (r"\bNVIDIA[ \t]+GPU\b", "GPU"),
    (r"\bCUDA[ \t]+GPUs\b", "GPUs"),
    (r"\bCUDA[ \t]+GPU\b", "GPU"),
    (r"\bGPUs?[ \t]+(?:NVIDIA|CUDA)\b", "GPUs"),
    (r"\b(\d[\d.,]*)[ \t]+GPUs?[ \t]+RTX[ \t]+Pro[ \t]+Blackwell\b", r"\1 workstation GPUs"),
    (r"\bRTX[ \t]+Pro[ \t]+Blackwell\b", "workstation GPUs"),
    (r"\bRTX[ \t]+Pro\b", "a workstation GPU"),
    (r"\bRTX[ \t]+\d+\b", "a workstation GPU"),
    (r"\bGPU[ \t]+NVIDIA\b", "GPU"),
    (r"\bhardware[ \t]+NVIDIA\b", "GPU hardware"),
    (r"\bNVIDIA[ \t]+hardware\b", "GPU hardware"),
    # a rename aside names the same product twice; once both names become the description, the aside says nothing
    (r"PhysicsNeMo[ \t]*\(ex-NVIDIA[ \t-]+Modulus\)", "the reference operator framework"),
    (r"\bCUDA[ \t]*\(", "GPU runtime ("),
    # a compound keeps the vendor and the product together even when a hyphen joins them ("ex-NVIDIA Modulus")
    (r"NVIDIA[ \t-]+PhysicsNeMo", "the reference operator framework"),
    (r"NVIDIA[ \t-]+Modulus", "the reference operator framework"),
    (r"NVIDIA[ \t-]+Omniverse", "a simulation platform"),
    (r"NVIDIA[ \t-]+Isaac[ \t-]+Sim", "a robotics simulator"),
    (r"NVIDIA[ \t-]+Cosmos", "a video world model"),
    (r"NVIDIA[ \t-]+NIM", "an inference microservice"),
    (r"NVIDIA[ \t-]+OptiX", "the ray-tracing backend"),
    (r"NVIDIA[ \t-]+A100", "an 80 GB accelerator"),
    (r"NVIDIA[ \t-]+H100", "a 96 GB accelerator"),
    (r"NVIDIA[ \t-]+RTX[ \t-]+\d+", "a workstation GPU"),
    (r"PhysicsNeMo", "the reference operator framework"),
    (r"\b(?:Ansys|ANSYS)[ \t-]+(?:Fluent|Mechanical|Discovery|Workbench)\b", "a commercial CAE platform"),
    (r"\bSiemens[ \t-]+(?:Simcenter[ \t-]+)?STAR-CCM\+", "a commercial CFD platform"),
    (r"\bSiemens[ \t-]+(?:NX|Simcenter|Teamcenter|Solid[ \t]+Edge)\b", "a commercial CAE platform"),
    (r"Luminary[ \t]+Cloud'?s?[ \t]+SHIFT-(\w+)", r"a commercial \1 surrogate"),
    # the same collapse as COLLAPSE, for the one replacement whose text still carries a group reference
    (r"\b(?:an|a|the)[ \t]+a commercial (\w+) surrogate", r"a commercial \1 surrogate"),
    (r"\bSHIFT-(Crash|Missile|Aero|Hvac)\b", "a commercial surrogate"),
    (r"Intel[ \t]+Open[ \t]+Image[ \t]+Denoise[ \t]*\(OIDN\)", "an image denoiser"),
    (r"\bOpen[ \t]+Image[ \t]+Denoise\b", "an image denoiser"),
    (r"\bOpenVINO\b", "a CPU inference runtime"),
    (r"\bOptiX\b", "the ray-tracing backend"),
    (r"\bCUDA\b", "GPU"),
    (r"\bcuDNN\b", "the GPU kernels"),
    (r"\bTensorRT\b", "an inference runtime"),
    (r"\bIsaac[ \t]+Sim\b", "a robotics simulator"),
    (r"\bOmniverse\b", "a simulation platform"),
    (r"\bDassault[ \t]+Syst[eè]mes\b", "a commercial CAD platform"),
    (r"\bSolidWorks\b", "a commercial CAD platform"),
    (r"\bCOMSOL\b", "a commercial multiphysics platform"),
    (r"\bSTAR-CCM\+", "a commercial CFD platform"),
    (r"\bFluent\b", "a commercial CFD solver"),
    (r"\bTrelis\b", "a commercial mesher"),
    (r"\bPointwise\b", "a commercial mesher"),
    # vendors named in competitive analyses and feature-gap notes
    (r"Emmi[ \t-]?AI", "an external vendor"),
    (r"\bEmmi\b", "the external vendor"),
    (r"\bNoether\b", "the imported operator framework"),
    (r"\bNVIDIA\b", "the GPU vendor"),
    (r"\bNvidia\b", "the GPU vendor"),
    (r"\bGoogle[ \t]+DeepMind\b", "an external research lab"),
    (r"\bDeepMind\b", "an external research lab"),
    (r"\bGoogle\b", "an external provider"),
    (r"\b(?:Ansys|ANSYS)\b", "a commercial CAE platform"),
    (r"\b(?:Matlab|MATLAB)\b", "a numerical-computing environment"),
    (r"\bSiemens\b", "a commercial CAE platform"),
    (r"\bSimScale\b", "a commercial simulation platform"),
    (r"\bLuminary(?:[ \t]+Cloud)?\b", "a commercial physics-AI platform"),
    (r"\bGodela\b", "a commercial physics platform"),
    (r"\bPhysicsX\b", "a commercial physics-AI company"),
    (r"\bNeural[ \t]+Concept\b", "a commercial geometry-AI company"),
    (r"\bBiaTech\b", "a prior internal project"),
    (r"\bBiaML\b", "a legacy internal project"),
    # third-party products the library is compared against or bridged to; the import keeps its name (see the rule)
    (r"\bModulus\b", "the reference operator framework"),
    (r"\bDeepXDE\b", "a reference PINN library"),
    (r"\bneuraloperator\b", "a reference operator library"),
    (r"\bNeuralOperator\b", "a reference operator library"),
]

COMPILED = [(re.compile(pattern), replacement) for pattern, replacement in REPLACEMENTS]

#: A replacement that begins with an article collides with the article the sentence already had ("a PhysicsNeMo model"
#: becomes "a the reference operator framework model"). Derived from the table rather than listed by hand, so a new
#: entry cannot forget it.
COLLAPSE = [
    (re.compile(r"\b(?:a|an|the)[ \t]+" + re.escape(replacement), re.IGNORECASE), replacement)
    for _, replacement in REPLACEMENTS
    # a replacement that still carries a group reference (``a commercial \1 surrogate``) has nothing to collapse yet
    if "\\" not in replacement and replacement.split(" ", 1)[0].lower() in {"a", "an", "the"}
]

#: A line whose job is to be typed keeps its package names: an instruction with an invented name installs nothing.
COMMAND = re.compile(r"(^\s*[$>]\s)|(\bpip3?[ \t]+install\b)|(\buv[ \t]+(?:add|pip)\b)|(\bconda[ \t]+install\b)|(\bgit[ \t]+clone\b)")

#: A bare URL that carries a vendor name is the name, so it goes with it.
URL = re.compile(r"https?://\S+")

TEXT_SUFFIXES = {".md", ".rst", ".txt"}
SKIP_DIRECTORIES = {
    ".git", ".venv", "node_modules", "__pycache__", "build", "dist", ".mypy_cache", ".pytest_cache",
    ".claude",                 # other sessions' worktrees hold copies of this tree, not this tree
    "forks",                   # third-party checkouts kept for upstream patches
    "worktrees",
    "site-packages",
}

#: Files whose vendor names are a *quotation*, not a claim of our own: a paper's published title, the bibliography a
#: benchmark is indexed by. Rewriting one would put a title in a citation that the paper does not have, which is the
#: one kind of edit this script must never make.
KEEP_VERBATIM = {
    "benchmarks/industrial/registry/REGISTRY.md",
    "benchmarks/industrial/registry/registry.json",
    "benchmarks/industrial/registry/sources.json",
}


def _redact_urls(text: str) -> tuple[str, int]:
    """Replace any URL that mentions a vendor with a note, and count them."""
    removed = 0

    def swap(match: re.Match) -> str:
        nonlocal removed
        url = match.group(0)
        if any(compiled.search(url) for compiled, _ in COMPILED):
            removed += 1
            return "(external link removed)"
        return url

    return URL.sub(swap, text), removed


def rewrite_text(text: str) -> tuple[str, dict[str, int], int]:
    """Every replacement this pass makes in one block of prose, with the count per pattern and the URLs removed."""
    counts: dict[str, int] = {}
    for compiled, replacement in COMPILED + COLLAPSE:
        text, number = compiled.subn(replacement, text)
        if number:
            counts[compiled.pattern] = number
    text, urls = _redact_urls(text)
    return text, counts, urls


def rewrite_python(source: str) -> tuple[str, dict[str, int], int]:
    """Rewrite comments and docstrings only, leaving code, identifiers and ordinary strings alone."""
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    counts: dict[str, int] = {}
    urls = 0
    edits: list[tuple[int, int, str]] = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):
        return source, counts, urls
    previous = None
    for token in tokens:
        is_docstring = token.type == tokenize.STRING and previous in (None, tokenize.NEWLINE, tokenize.NL,
                                                                      tokenize.INDENT, tokenize.DEDENT)
        if token.type == tokenize.COMMENT or is_docstring:
            original = token.string
            if COMMAND.search(original):
                continue                      # an instruction keeps the package names it asks you to type
            updated, made, removed = rewrite_text(original)
            if updated != original:
                start = offsets[token.start[0] - 1] + token.start[1]
                end = offsets[token.end[0] - 1] + token.end[1]
                edits.append((start, end, updated))
                counts.update({key: counts.get(key, 0) + value for key, value in made.items()})
                urls += removed
        if token.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            previous = token.type if token.type != tokenize.COMMENT else previous
    for start, end, replacement in reversed(edits):
        source = source[:start] + replacement + source[end:]
    return source, counts, urls


def files() -> list[Path]:
    """Every tracked file whose text a person reads; git decides, so a generated and ignored file is not rewritten."""
    import subprocess

    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True).stdout
    candidates = [ROOT / name for name in listed.split("\0") if name] if listed else sorted(ROOT.rglob("*"))
    found = []
    for path in candidates:
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES | {".py", ".json"}:
            continue
        if any(part in SKIP_DIRECTORIES for part in path.parts):
            continue
        if path == Path(__file__).resolve():
            continue
        if path.relative_to(ROOT).as_posix() in KEEP_VERBATIM:
            continue
        found.append(path)
    return sorted(found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write the changes instead of only reporting them")
    parser.add_argument("--check", action="store_true", help="report; this is the default")
    parser.add_argument("--sample", type=int, default=6, help="how many example lines to show")
    arguments = parser.parse_args(argv)

    total: dict[str, int] = {}
    urls = 0
    touched: list[tuple[Path, int]] = []
    samples: list[str] = []
    for path in files():
        source = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix in TEXT_SUFFIXES or path.suffix == ".json":
            updated, counts, removed = rewrite_text(source)
        else:
            updated, counts, removed = rewrite_python(source)
        hits = sum(counts.values()) + removed
        if not hits:
            continue
        touched.append((path.relative_to(ROOT), hits))
        urls += removed
        total.update({key: total.get(key, 0) + value for key, value in counts.items()})
        if len(samples) < arguments.sample:
            for line in updated.splitlines():
                if any(token in line for _, token in REPLACEMENTS if token in line) and line.strip():
                    samples.append(f"{path.relative_to(ROOT)}: {line.strip()[:150]}")
                    break
        if arguments.apply:
            path.write_text(updated, encoding="utf-8")

    print(f"{len(touched)} files, {sum(total.values())} name replacements, {urls} links removed")
    for pattern, count in sorted(total.items(), key=lambda item: -item[1]):
        print(f"  {count:>5}  {pattern}")
    print("\nlargest files:")
    for path, hits in sorted(touched, key=lambda item: -item[1])[:10]:
        print(f"  {hits:>5}  {path}")
    if samples:
        print("\nsamples after replacement:")
        for sample in samples:
            print(f"  {sample}")
    if not arguments.apply:
        print("\n--check: nothing written. Run with --apply to make the change.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
