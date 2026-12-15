#!/usr/bin/env python
"""F4 - SBOM: SPDX 2.3 and CycloneDX 1.5 inventories, direct and transitive dependencies.

The components come from the same inventory as F0 (:mod:`inventory`): the root package, the declared
dependencies and the closure of what is installed in the recording interpreter (``--python``), with
each distribution's licence read from its metadata. A declared dependency the environment does not
have is not invented: it is listed in the completeness block (``unobserved``), so a reader sees
exactly how much of the declaration the SBOM covers.

Two documents are written for the release of the repository:

* ``pinneapple-<version>.spdx.json``   - SPDX 2.3 JSON, with DESCRIBES/DEPENDS_ON relationships;
* ``pinneapple-<version>.cdx.json``    - CycloneDX 1.5 JSON, with components, hashes of nothing claimed,
  licenses, purls and a dependency graph.

``--check`` validates the documents structurally, refuses an empty or mismatched version, and checks
that every declared dependency is either a component or named unobserved.

    python scripts/compliance/sbom.py --python path/to/python --write
    python scripts/compliance/sbom.py --check
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inventory  # noqa: E402
import policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "compliance" / "sbom"
SCHEMA = "pinneapple.sbom/1"


def _spdx_id(name: str, version: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9.-]", "-", f"{name}-{version}").strip("-")
    return f"SPDXRef-Package-{safe}"


def _purl(name: str, version: str) -> str:
    normalised = re.sub(r"[-_.]+", "-", name.lower())
    return f"pkg:pypi/{quote(normalised)}@{quote(version)}"


def _spdx_licence(raw: str) -> tuple[str, str]:
    """(SPDX expression or NOASSERTION, original text)."""
    if not raw:
        return "NOASSERTION", ""
    ids = policy.licences_in(raw)
    if not ids:
        return "NOASSERTION", raw
    # keep only canonical ids (policy.licences_in keeps unknown raw tokens too)
    canonical = [i for i in ids if i in policy.LICENCES]
    if not canonical:
        return "NOASSERTION", raw
    if len(canonical) == 1:
        return canonical[0], raw
    # preserve AND/OR if the raw text had them; otherwise it was a comma list (an OR choice)
    if re.search(r"\bAND\b", raw, re.I):
        return " AND ".join(canonical), raw
    return " OR ".join(canonical), raw


def _build_spdx(inv: dict[str, Any], created: str) -> dict[str, Any]:
    repo = inv["repository"]
    root_id = "SPDXRef-Package-pinneapple"
    packages = [{
        "SPDXID": root_id,
        "name": repo["name"],
        "versionInfo": repo["version"],
        "downloadLocation": "NOASSERTION",
        "filesAnalyzed": False,
        "licenseConcluded": repo.get("licence") or "Apache-2.0",
        "licenseDeclared": repo.get("licence") or "Apache-2.0",
        "copyrightText": "Copyright (c) 2026 Pinneapple contributors",
        "comment": "Declared dependencies not installed in the recording environment: "
                   + (", ".join(inv["transitive_dependencies"]["summary"].get("declared_not_installed", [])) or "none"),
    }]
    relationships = [{"spdxElementId": "SPDXRef-DOCUMENT", "relationshipType": "DESCRIBES",
                      "relatedSpdxElement": root_id}]
    names_present: dict[str, str] = {}
    pkgs = [p for p in inv["transitive_dependencies"]["packages"] if p["direct"] or p["transitive"]]
    for p in pkgs:
        sid = _spdx_id(p["name"], p["version"])
        names_present[p["normalised_name"]] = sid
        expr, raw = _spdx_licence(p.get("licence", ""))
        packages.append({
            "SPDXID": sid,
            "name": p["name"],
            "versionInfo": p["version"],
            "downloadLocation": "NOASSERTION",
            "filesAnalyzed": False,
            "licenseConcluded": expr,
            "licenseDeclared": expr,
            "copyrightText": "NOASSERTION",
            "externalRefs": [{"referenceCategory": "PACKAGE-MANAGER", "referenceType": "purl",
                              "referenceLocator": _purl(p["name"], p["version"])}],
            "comment": ("direct" if p["direct"] else "transitive") + (f"; licence text: {raw}" if raw and expr == "NOASSERTION" else ""),
        })
        if p["direct"]:
            relationships.append({"spdxElementId": root_id, "relationshipType": "DEPENDS_ON",
                                  "relatedSpdxElement": sid})
    for p in pkgs:
        sid = names_present[p["normalised_name"]]
        for req in p.get("requires", []):
            if req in names_present and names_present[req] != sid:
                relationships.append({"spdxElementId": sid, "relationshipType": "DEPENDS_ON",
                                      "relatedSpdxElement": names_present[req]})
    # SPDX 2.3 requires every LicenseRef used in an expression to have an extracted-licensing-info entry.
    refs = sorted({p["licenseDeclared"] for p in packages
                   if isinstance(p.get("licenseDeclared"), str) and p["licenseDeclared"].startswith("LicenseRef-")})
    extracted = [{"licenseId": ref,
                  "name": ref.removeprefix("LicenseRef-"),
                  "extractedText": f"Custom licence {ref}; the component's own licence text governs.",
                  "comment": "Classified by docs/compliance/POLICY.md; see THIRD_PARTY_REGISTRY.json."}
                 for ref in refs]
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"{repo['name']}-{repo['version']}",
        "documentNamespace": f"https://pinneapple.ai/spdx/{repo['name']}-{repo['version']}-{created[:10]}",
        "creationInfo": {"created": created, "creators": ["Tool: pinneapple-compliance-1.0"]},
        "packages": packages,
        "relationships": relationships,
        "hasExtractedLicensingInfos": extracted,
    }


def _build_cdx(inv: dict[str, Any], created: str) -> dict[str, Any]:
    repo = inv["repository"]
    unobserved = inv["transitive_dependencies"]["summary"].get("declared_not_installed", [])
    components = []
    deps: dict[str, list[str]] = {}
    root_ref = _purl(repo["name"], repo["version"])
    pkgs = [p for p in inv["transitive_dependencies"]["packages"] if p["direct"] or p["transitive"]]
    for p in pkgs:
        ref = _purl(p["name"], p["version"])
        expr, _ = _spdx_licence(p.get("licence", ""))
        lic = ([{"license": {"id": expr}}] if expr != "NOASSERTION" and " " not in expr
               else [{"expression": expr}] if expr != "NOASSERTION"
               else ([{"license": {"name": p["licence"]}}] if p.get("licence") else []))
        components.append({
            "type": "library", "bom-ref": ref, "name": p["name"], "version": p["version"], "purl": ref,
            "licenses": lic,
            "properties": [{"name": "compliance:relation", "value": "direct" if p["direct"] else "transitive"},
                           {"name": "compliance:scopes", "value": ",".join(p.get("scopes", []))},
                           {"name": "licence:declared", "value": p.get("licence", "")}],
        })
        deps[ref] = [ _purl(r, next((q["version"] for q in pkgs if q["normalised_name"] == r), ""))
                      for r in p.get("requires", []) if any(q["normalised_name"] == r for q in pkgs)]
    deps[root_ref] = [_purl(p["name"], p["version"]) for p in pkgs if p["direct"]]
    serial_seed = f"{repo['name']}-{repo['version']}-{created[:10]}"
    return {
        "bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1,
        "serialNumber": f"urn:uuid:{_uuid_from(serial_seed)}",
        "metadata": {
            "timestamp": created,
            "tools": [{"vendor": "PINNeAPPle", "name": "pinneapple-compliance", "version": "1.0"}],
            "component": {"type": "library", "bom-ref": root_ref, "name": repo["name"],
                          "version": repo["version"], "licenses": [{"license": {"id": repo.get("licence") or "Apache-2.0"}}],
                          "purl": root_ref},
            "properties": [
                {"name": "compliance:environment", "value": str(inv.get("environment", {}))},
                {"name": "compliance:unobserved", "value": ",".join(unobserved)},
                {"name": "compliance:generator", "value": SCHEMA},
            ],
        },
        "components": components,
        "dependencies": [{"ref": k, "dependsOn": v} for k, v in sorted(deps.items())],
    }


def _uuid_from(text: str) -> str:
    import hashlib
    h = hashlib.sha256(text.encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-5{h[13:16]}-8{h[17:20]}-{h[20:32]}"


def validate_spdx(doc: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if doc.get("spdxVersion") != "SPDX-2.3":
        problems.append("SPDX: spdxVersion is not SPDX-2.3")
    for key in ("SPDXID", "name", "dataLicense", "documentNamespace", "creationInfo", "packages", "relationships"):
        if key not in doc:
            problems.append(f"SPDX: missing {key}")
    ids = {p.get("SPDXID") for p in doc.get("packages", [])}
    if len(doc.get("packages", [])) < 2:
        problems.append("SPDX: fewer than two packages (root + dependency)")
    for rel in doc.get("relationships", []):
        for k in ("spdxElementId", "relationshipType", "relatedSpdxElement"):
            if k not in rel:
                problems.append(f"SPDX: relationship missing {k}")
        if rel.get("relatedSpdxElement") not in ids and rel.get("spdxElementId") not in ids | {"SPDXRef-DOCUMENT"}:
            problems.append(f"SPDX: relationship points at unknown element {rel}")
    for p in doc.get("packages", []):
        if not p.get("licenseDeclared"):
            problems.append(f"SPDX: package {p.get('name')} has no licenseDeclared")
    return problems


def validate_cdx(doc: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if doc.get("bomFormat") != "CycloneDX" or doc.get("specVersion") != "1.5":
        problems.append("CycloneDX: bomFormat/specVersion must be CycloneDX 1.5")
    if not doc.get("metadata", {}).get("component"):
        problems.append("CycloneDX: metadata.component missing")
    comps = doc.get("components", [])
    if not comps:
        problems.append("CycloneDX: no components")
    for c in comps:
        for k in ("type", "name", "version", "bom-ref"):
            if not c.get(k):
                problems.append(f"CycloneDX: component missing {k}: {c.get('name')}")
    refs = {c["bom-ref"] for c in comps if c.get("bom-ref")} | {doc.get("metadata", {}).get("component", {}).get("bom-ref")}
    for d in doc.get("dependencies", []):
        if d.get("ref") not in refs:
            problems.append(f"CycloneDX: dependency ref unknown: {d.get('ref')}")
        for dep in d.get("dependsOn", []):
            if dep.split("@")[0] not in {r.split("@")[0] for r in refs}:
                problems.append(f"CycloneDX: dependsOn unknown package: {dep}")
    return problems


def check_documents(spdx: dict[str, Any], cdx: dict[str, Any], inv: dict[str, Any]) -> list[str]:
    problems = validate_spdx(spdx) + validate_cdx(cdx)
    repo = inv["repository"]
    if spdx.get("name") != f"{repo['name']}-{repo['version']}":
        problems.append(f"SPDX: name {spdx.get('name')!r} does not match repository {repo['name']}-{repo['version']}")
    root = cdx.get("metadata", {}).get("component", {})
    if root.get("version") != repo["version"]:
        problems.append(f"CycloneDX: root version {root.get('version')!r} != {repo['version']!r}")
    cdx_names = {inventory.normalise_name(c["name"]) for c in cdx.get("components", [])}
    spdx_names = {inventory.normalise_name(p["name"]) for p in spdx.get("packages", [])}
    unobserved = {inventory.normalise_name(n) for n in
                  inv["transitive_dependencies"]["summary"].get("declared_not_installed", [])}
    for name in sorted({inventory.normalise_name(d["name"]) for reqs in inv["direct_dependencies"].values() for d in reqs}):
        if name in cdx_names or name in spdx_names or name in unobserved:
            continue
        problems.append(f"declared dependency {name} is neither a component nor listed as unobserved")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--python", default=None, help="interpreter whose installed set is the SBOM's transitive closure")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true", help="validate the committed SBOMs against the tree")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    inv = inventory.build_inventory(args.python)
    version = inv["repository"]["version"]
    created = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    spdx = _build_spdx(inv, created)
    cdx = _build_cdx(inv, created)
    if args.write:
        out_dir.mkdir(parents=True, exist_ok=True)
        spdx_path = out_dir / f"pinneapple-{version}.spdx.json"
        cdx_path = out_dir / f"pinneapple-{version}.cdx.json"
        spdx_path.write_text(json.dumps(spdx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        cdx_path.write_text(json.dumps(cdx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {spdx_path}\nwrote {cdx_path}", file=sys.stderr)
    problems = validate_spdx(spdx) + validate_cdx(cdx)
    if args.check:
        spdx_path = out_dir / f"pinneapple-{version}.spdx.json"
        cdx_path = out_dir / f"pinneapple-{version}.cdx.json"
        if not spdx_path.is_file() or not cdx_path.is_file():
            problems.append(f"SBOM documents not found in {out_dir}: expected pinneapple-{version}.*")
        else:
            committed_spdx = json.loads(spdx_path.read_text(encoding="utf-8"))
            committed_cdx = json.loads(cdx_path.read_text(encoding="utf-8"))
            problems += check_documents(committed_spdx, committed_cdx, inv)
        for p in problems:
            print(f"  ✗ {p}", file=sys.stderr)
        if not problems:
            print(f"  ✓ SBOM gate: SPDX 2.3 and CycloneDX 1.5 valid for pinneapple {version} "
                  f"({len(spdx['packages']) - 1} dependency packages)")
        return 1 if problems else 0
    print(f"SPDX {spdx['spdxVersion']}: {len(spdx['packages'])} packages, {len(spdx['relationships'])} relationships; "
          f"CycloneDX {cdx['specVersion']}: {len(cdx['components'])} components")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
