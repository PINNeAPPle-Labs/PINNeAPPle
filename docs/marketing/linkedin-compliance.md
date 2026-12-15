# LinkedIn post — compliance program (English)

Open-source physics AI and commercial software can coexist — if the boundary is engineered, not assumed.

Over the last weeks we rebuilt the compliance layer of PINNeAPPle around one distinction that is easy to miss: a
licence can restrict distribution without restricting commercial use.

What changed:

- PINNeAPPle Core remains Apache-2.0.
- 108/108 declared dependencies now have a recorded licence; 26 scientific implementations have verified provenance.
- SPDX 2.3 and CycloneDX 1.5 SBOMs are generated and validated.
- The release gate checks GPL/AGPL boundaries, forbidden top-level imports and commercial extras.
- Gmsh moved out of the commercial image: the Python bindings are research-only, and commercial deployments use a
  separately installed executable out-of-process.
- OpenFOAM and CalculiX remain separate processes, not linked code.
- Noether and AB-UPT stay research-only.
- The policy now evaluates the operation: research, internal commercial use, hosted SaaS, customer-managed
  installation, separate process, in-process, redistribution, combined work and generated assets.

Why it matters: GPL does not forbid commercial use. It constrains the distribution of a combined program. Treating
"GPL" as a blanket "no" is as wrong as treating an in-process import as harmless.

We also audited 42 repositories: 0 high-risk, 0 without a licence file.

This is an interim engineering policy, not a legal opinion. The formal review is still open — and that is the point:
the code enforces the boundary while the lawyers review it.

#OpenSource #PhysicsAI #SBOM #SoftwareCompliance #GPL #Apache2 #Engineering
