"""Compliance infrastructure for PINNeAPPle (F0-F9 of the compliance program).

The scripts in this package are the machine-checkable half of
``docs/compliance/POLICY.md``:

``inventory.py``          F0 - repository, dependency, solver, model and dataset inventory
``scan_report.py``        F1 - ScanCode output normalised into licence findings and a gate
``provenance.py``         F2 - provenance registry built from the harvest ledger and NOTICE
``commercial_profile.py`` F3 - commercial profile, isolation checks and remediation record
``sbom.py``               F4 - SPDX 2.3 and CycloneDX 1.5 SBOMs, direct and transitive
``repo_sbom.py``          F4/F8 - the same two documents for any ecosystem repository
``gate.py``               F6 - local compliance gate, normal and commercial profile
``release_gate.py``       F6 - release blocker: refuses an incompatible release
``audit_ecosystem.py``    F8 - the same checks over every repository in the workspace

The legal decisions behind the Gmsh boundary, TOST/OpenUSD and Noether/AB-UPT are recorded in
``docs/compliance/LEGAL_DECISIONS.md`` and ``docs/adr/ADR-0001-gmsh-license-boundary.md``.
"""
