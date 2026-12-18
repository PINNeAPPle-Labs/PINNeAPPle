"""Compute the validation status of every item in ``pinneapple_catalog.methods`` from the test suites.

The unit of evidence is a single test function (``def test_...`` block, plus the file's
imports). A test exercises an item when the block (or the imports) contains one of the
item's probes; it is a *reference* test when the same block also compares against an
independent reference: closed-form / analytical / exact solution, manufactured solution,
or a published / tabulated value. Working per function (not per file) avoids crediting an
item with a reference comparison that belongs to another test in the same file.

    python scripts/build_method_status.py        # writes pinneapple_catalog/method_status.json
    python scripts/build_method_status.py --public --markdown   # ... and docs/validation_status.md + the team page

Status per item: ``validated`` (>= 1 reference test), ``tested`` (tests but no reference
test) or ``untested``. The JSON keeps the evidence (test file names) so every status can
be audited by hand.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def _load_methods():
    """src/pinneapple_catalog/methods.py on its own: the package __init__ pulls in torch, the catalog needs nothing."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_catalog_methods", os.path.join(ROOT, "src", "pinneapple_catalog", "methods.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                       # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


_methods = _load_methods()
METHODS = _methods.METHODS

# PINNeAPPle-CFD's tests cover the pipe-flow equations (E45-E50) and P9; the sibling checkout is
# the default, PINNEAPPLE_CFD_TESTS points elsewhere (e.g. when running from a separate worktree).
CFD_TESTS = os.environ.get("PINNEAPPLE_CFD_TESTS", os.path.join(os.path.dirname(ROOT), "PINNeAPPle-CFD", "tests"))
TEST_DIRS = [os.path.join(ROOT, "tests"), CFD_TESTS]
REFERENCE = re.compile(
    r"analytic(?:al)?[ _](?:solution|profile|value|result|reference|formula|limit)|closed[- _]form|"
    r"exact[ _](?:solution|value|profile|traveling|travelling)|\bexact\s*=|\bdef exact\b|u_exact|_exact\b|manufactured|\bMMS\b|"
    r"published (?:value|result|table|number|figure)|tabulated|Ghia|Hansen|Incropera|Schlichting|"
    r"Howarth|reference solution|literature value",
    re.IGNORECASE,
)


def _test_files():
    for d in TEST_DIRS:
        for dirpath, _, names in os.walk(d):
            for n in names:
                if n.startswith("test_") and n.endswith(".py"):
                    path = os.path.join(dirpath, n)
                    with open(path, encoding="utf-8", errors="ignore") as f:
                        rel = os.path.relpath(path, d)
                        repo = "PINNeAPPle/tests" if d == TEST_DIRS[0] else "PINNeAPPle-CFD/tests"
                        yield f"{repo}/{rel}", f.read()


def _own_body(block: str) -> str:
    """Cut the block where the test's indentation ends (module-level lines after it belong to no test)."""
    lines = block.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    kept = [lines[0]]
    for line in lines[1:]:
        if line.strip() and (len(line) - len(line.lstrip())) <= indent and not line.lstrip().startswith((")", "]", "}")):
            break
        kept.append(line)
    return "\n".join(kept)


# Manual review of the automatic result (2026-09-24). Each entry says why the scan was wrong.
OVERRIDES = {
    "S21": ("tested", "the only 'reference' hit is an OPC-UA live-stream test; no state-estimation "
                      "result is compared with an independent reference"),
    # 2026-09-27: presets whose probe is their PDE kind get credit from the equation's exact-solution
    # test; that validates the governing equation (E24 / E32), not the preset's geometry and BCs.
    "P2.8": ("tested", "only the thermoelasticity_2d residual is validated (E24, free thermal expansion); "
                       "the preset's own geometry/BCs are not compared with a reference"),
    "P6.6": ("tested", "only the heston_pde_2d residual is validated (E32, exact claim prices); the preset's "
                       "own domain/terminal/boundary conditions are not compared with a reference"),
}


def _uses_import(header: str, body: str, probes) -> bool:
    """The probe is only in the imports: count the test when it uses a name imported on a probe line."""
    for line in header.splitlines():
        if line.lstrip().startswith(("import ", "from ")) and any(p in line for p in probes):
            names = re.findall(r"import\s+(.+)", line)
            for n in (names[0].replace("(", "").replace(")", "").split(",") if names else []):
                n = n.split(" as ")[-1].strip()
                if n and re.search(rf"\b{re.escape(n)}\b", body):
                    return True
    return False


def scan() -> dict:
    """The payload a fresh scan produces: every method, its status and the tests behind it. Writes nothing."""
    files = list(_test_files())
    blocks = []  # (file, test name, header+body text)
    for name, text in files:
        parts = re.split(r"(?m)^(?=(?:    )?(?:async )?def test_)", text)
        header, tests = parts[0], parts[1:]
        for body in tests:
            test_name = re.match(r"\s*(?:async )?def (test_\w+)", body).group(1)
            blocks.append((name, test_name, header, _own_body(body)))
    out = {}
    for m in METHODS:
        ref, other = set(), set()
        for name, test_name, header, body in blocks:
            if any(p in body for p in m.probes) or (any(p in header for p in m.probes) and _uses_import(header, body, m.probes)):
                (ref if REFERENCE.search(body) else other).add(f"{name}::{test_name}")
        ref, other = sorted(ref), sorted(other - ref)
        status = "validated" if ref else ("tested" if other else "untested")
        entry = {"status": status, "reference_tests": ref, "other_tests": other}
        if m.id in OVERRIDES:
            entry["status"], entry["override"] = OVERRIDES[m.id]
        out[m.id] = entry
    payload = {
        "generated_on": _dt.date.today().isoformat(),
        "rule": "validated = a test exercising the item compares against an independent reference "
                "(closed form, manufactured solution, published/tabulated value)",
        "test_files_scanned": len(files),
        "test_functions_scanned": len(blocks),
        "methods": out,
    }
    return payload


STATUS_PATH = os.path.join(ROOT, "src", "pinneapple_catalog", "method_status.json")


def write_status(payload: dict | None = None) -> str:
    """Write the scan to ``pinneapple_catalog/method_status.json`` and report what it found."""
    payload = scan() if payload is None else payload
    with open(STATUS_PATH, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    counts = {}
    for v in payload["methods"].values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    print(f"{payload['test_files_scanned']} test files scanned -> {STATUS_PATH}")
    print(counts)
    return STATUS_PATH


def drift(payload: dict | None = None, committed_path: str | None = None) -> dict:
    """What a fresh scan says that the committed file does not: statuses, credited tests, counts.

    The snapshot is a generated artifact that two readers treat as a contract (the PC901 rule of
    ``pinneapple_check``, and the fixtures in ``examples/physics_check/fail``). A refresh that moves a status
    therefore has to move both, in one reviewable commit; this is what makes the divergence visible while it is
    still small, instead of it arriving as a red build (issue #1884).
    """
    payload = scan() if payload is None else payload
    path = committed_path or STATUS_PATH
    with open(path) as f:
        committed = json.load(f)
    old, new = committed.get("methods", {}), payload["methods"]
    statuses = {k: (old.get(k, {}).get("status"), new[k]["status"])
                for k in sorted(new) if old.get(k, {}).get("status") != new[k]["status"]}
    gone = sorted(set(old) - set(new))
    tests = {}
    for k in sorted(set(old) & set(new)):
        a = set(old[k].get("reference_tests", [])) | set(old[k].get("other_tests", []))
        b = set(new[k]["reference_tests"]) | set(new[k]["other_tests"])
        if a != b:
            tests[k] = {"added": sorted(b - a), "removed": sorted(a - b)}
    counts = {key: (committed.get(key), payload[key]) for key in ("generated_on", "test_files_scanned",
                                                                 "test_functions_scanned")
              if committed.get(key) != payload[key]}
    return {"statuses": statuses, "missing": gone, "tests": tests, "counts": counts,
            "clean": not (statuses or gone or tests)}


def report(d: dict, out=sys.stdout) -> None:
    """The drift as a short summary a person can read in a job log."""
    if d["clean"]:
        print("method status: a fresh scan agrees with the committed snapshot (dates and counts aside)", file=out)
        return
    if d["statuses"]:
        print(f"method status: {len(d['statuses'])} status change(s) against the committed snapshot:", file=out)
        for k, (a, b) in d["statuses"].items():
            print(f"  {k:10s} {a} -> {b}", file=out)
    if d["missing"]:
        print(f"method status: {len(d['missing'])} method(s) in the snapshot are no longer in the catalog: "
              f"{', '.join(d['missing'][:12])}", file=out)
    if d["tests"]:
        n_added = sum(len(v["added"]) for v in d["tests"].values())
        n_removed = sum(len(v["removed"]) for v in d["tests"].values())
        print(f"method status: {len(d['tests'])} method(s) have different evidence "
              f"({n_added} test(s) newly credited, {n_removed} no longer credited)", file=out)
    for key, (a, b) in d["counts"].items():
        print(f"  {key}: {a} -> {b}", file=out)
    print("refresh with: python scripts/build_method_status.py --public --markdown  (and update "
          "examples/physics_check/fail/expected.json if a status changed)", file=out)


def main() -> None:
    write_status()


if __name__ == "__main__" and "--check-public" not in sys.argv and "--check" not in sys.argv:
    main()


def write_markdown(status_path: str | None = None) -> str:
    """Render docs/dev/CATALOGO_METODOS.md (Portuguese, for the team) from the catalog + status JSON."""
    list_methods, method_status = _methods.list_methods, _methods.method_status

    status = method_status()
    label = {"validated": "✅ validado", "tested": "🟡 testado, sem referência", "untested": "⚪ sem teste"}
    titles = {"solver": "A. Solvers (S)", "training": "B. Métodos de treino (T)",
              "equation": "C. Equações físicas (E)", "problem": "D. Problemas físicos (P)"}
    lines = [
        "# Catálogo de métodos do PINNeAPPle",
        "",
        "> Gerado por `scripts/build_method_status.py` a partir de `pinneapple_catalog/methods.py` e dos testes. "
        "Não editar à mão: rode o script de novo.",
        "",
        "**Regra (D5 de `PEDIDOS_2026-09-24.md`):** ✅ = existe teste que compara o método com uma referência "
        "independente (solução fechada, solução manufaturada, valor publicado ou tabelado), na mesma função de "
        "teste. 🟡 = há teste, mas nenhum compara com referência. ⚪ = nenhum teste encontrado. "
        "Só ✅ entra na lista oficial (`validated_methods()`). O resto fica **pendente: paper + benchmark**; "
        "nenhum código foi apagado.",
        "",
        "Referências: \"no código\" = já citadas no docstring do módulo; \"adicionadas\" = fonte canônica "
        "incluída no catálogo porque o código não citava nada. Todo arXiv foi conferido contra o título em 2026-09-24.",
        "",
    ]
    counts = {}
    for m in list_methods():
        s = status.get(m.id, {}).get("status", "untested")
        counts.setdefault(m.category, {}).setdefault(s, 0)
        counts[m.category][s] += 1
    lines += ["| Categoria | ✅ | 🟡 | ⚪ |", "|---|---|---|---|"]
    for cat, t in titles.items():
        c = counts.get(cat, {})
        lines.append(f"| {t} | {c.get('validated', 0)} | {c.get('tested', 0)} | {c.get('untested', 0)} |")
    for cat, title in titles.items():
        lines += ["", f"## {title}", ""]
        for m in list_methods(cat):
            st = status.get(m.id, {})
            lines.append(f"### {m.id} — {m.name}")
            lines.append(f"- **Estado:** {label[st.get('status', 'untested')]}")
            if st.get("override"):
                lines.append(f"- **Revisão manual:** {st['override']}")
            ev = st.get("reference_tests") or st.get("other_tests") or []
            if ev:
                more = f" (+{len(ev) - 3})" if len(ev) > 3 else ""
                lines.append(f"- **Evidência:** " + "; ".join(f"`{e}`" for e in ev[:3]) + more)
            lines.append(f"- **Código:** " + ", ".join(f"`{c}`" for c in m.code))
            if m.equations:
                lines.append(f"- **Equações:** {', '.join(m.equations)}")
            if m.refs_in_code:
                lines.append("- **Referências no código:** " + " · ".join(m.refs_in_code))
            if m.refs_added:
                lines.append("- **Referências adicionadas:** " + " · ".join(m.refs_added))
            if not m.references and m.category != "problem":
                lines.append("- **Referências:** nenhuma fonte encontrada — pendente de paper")
            lines.append("")
    dest = os.path.join(ROOT, "docs", "dev", "CATALOGO_METODOS.md")
    with open(dest, "w") as f:
        f.write("\n".join(lines))
    return dest


PUBLIC_PAGE = os.path.join(ROOT, "docs", "validation_status.md")


def render_public_page() -> str:
    """The public validation-status page (English), from the catalog and ``method_status.json`` only, so it can be
    rebuilt and checked without the test suites (``tests/test_validation_status_page.py`` keeps it in sync)."""
    _STATUS_PATH, list_methods, method_status = _methods._STATUS_PATH, _methods.list_methods, _methods.method_status

    with open(_STATUS_PATH) as f:
        generated_on = json.load(f).get("generated_on", "")
    status = method_status()
    label = {"validated": "validated", "tested": "tested, no reference", "untested": "no test"}
    titles = {"solver": "Solvers", "training": "Training methods", "equation": "Physical equations",
              "problem": "Physical problems"}
    total = {"validated": 0, "tested": 0, "untested": 0}
    rows = []
    for cat, title in titles.items():
        c = {"validated": 0, "tested": 0, "untested": 0}
        for m in list_methods(cat):
            c[status.get(m.id, {}).get("status", "untested")] += 1
        for k in c:
            total[k] += c[k]
        rows.append(f"| {title} | {c['validated']} | {c['tested']} | {c['untested']} |")
    lines = [
        "# Validation status",
        "",
        "Generated by `scripts/build_method_status.py --public` from `pinneapple_catalog/methods.py` and "
        f"`pinneapple_catalog/method_status.json` (test scan of {generated_on}). Do not edit by hand.",
        "",
        "**Rule.** An item is *validated* when at least one test function that exercises it compares the result "
        "with an independent reference (closed-form or manufactured solution, published or tabulated value). "
        "*Tested* means it has tests, none of which compares with a reference. Only validated items are in "
        "`pinneapple_catalog.validated_methods()`. Every status lists its evidence in `method_status.json`.",
        "",
        "| Category | Validated | Tested, no reference | No test |",
        "|---|---:|---:|---:|",
        *rows,
        f"| **All** | **{total['validated']}** | **{total['tested']}** | **{total['untested']}** |",
    ]
    for cat, title in titles.items():
        lines += ["", f"## {title}", "", "| Id | Item | Status | Reference tests | Other tests |", "|---|---|---|---:|---:|"]
        for m in list_methods(cat):
            st = status.get(m.id, {})
            name = st.get("status", "untested")
            mark = {"validated": "✅", "tested": "🟡", "untested": "⚪"}[name]
            lines.append(f"| {m.id} | {m.name.replace('|', '/')} | {mark} {label[name]} | "
                         f"{len(st.get('reference_tests', []))} | {len(st.get('other_tests', []))} |")
    return "\n".join(lines) + "\n"


def write_public_page() -> str:
    with open(PUBLIC_PAGE, "w") as f:
        f.write(render_public_page())
    return PUBLIC_PAGE


if __name__ == "__main__" and "--markdown" in sys.argv:
    print(write_markdown())
if __name__ == "__main__" and "--public" in sys.argv:
    print(write_public_page())
if __name__ == "__main__" and "--check" in sys.argv:
    _d = drift()
    report(_d)
    # --report: print it and pass, which is what a job that watches for drift wants; without it, drift fails.
    sys.exit(0 if (_d["clean"] or "--report" in sys.argv) else 1)
if __name__ == "__main__" and "--check-public" in sys.argv:
    with open(PUBLIC_PAGE) as _f:
        if _f.read() != render_public_page():
            sys.exit("docs/validation_status.md is out of date: run python scripts/build_method_status.py --public --markdown")
    with open(os.path.join(ROOT, "src", "pinneapple_catalog", "method_status.json")) as _f:
        print("validation status page in sync with the scan of", json.load(_f)["generated_on"])
