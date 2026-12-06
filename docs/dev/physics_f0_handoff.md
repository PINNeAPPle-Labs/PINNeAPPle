# F0 local handoff
CI/CD disabled by maintainer. Do not enable it as part of this work.

## Confirmed source contracts
- PhysicalProblem.from_preset(name, **overrides), to_dict/from_dict, fingerprint, validate, dimensions, with_parameters: reuse rather than replace.
- solving.list_methods(kind=None), analytic_for(problem), register_method, register_analytic, Solution.to_experiment: preserve dispatch and persistence.
- EvidenceLedger.record/run/admission/admits, EvidenceEntry.seal/valid, canonical_json and sha256_json: reuse for evidence integrity and input-bound admission.
- PhysicsContract.from_mapping/from_file/evaluate and ContractVerdict: reuse for acceptance policies.
- ValidatedDomain.assess/extend/prioritize, GeometryEvidence and DomainPolicy: reuse for geometric domain checks; do not assume arbitrary geometry is validated.
- Dependency graph, recursive entity validation and invalidation remain F1/F2 integration work.

## Existing backlog reuse
#3319 epic; #3320 core registry; #3321–#3326 foundational domains; #3327 composition; #3328 high-level API; #3329 evidence; #3330 product integration; #3331 conservation laws; #3332–#3336 advanced domains; #3337 compiler; #3338 discovery; #3339 text-to-graph; #3340 hybrid; #3341 benchmarks; #3342 assemblies; #3343 robustness.
Search also surfaced closed X3 core Field/Mesh/Domain/Geometry and X4 physics operators issues. Closed status alone is not proof of implementation completeness; inspect source before extending. Do not create duplicate epics.

## Local execution
From a clean checkout of feat/physics-library-inventory, with the project dependencies installed:
```sh
python -m pip install -e . pytest
python scripts/run_physics_f0_local.py --output /tmp/pinneapple-f0
```
Review source.json, registry.json, tests.xml, execution.json and logs. Resolve parse/load errors and duplicate IDs; classify uncatalogued implementations and reconcile equation links. Record unsupported solver combinations explicitly. A zero process exit is not semantic audit completion.
The current environment cannot resolve github.com for a full clone; connector source inspection is partial. No full test execution or exhaustive census is claimed. F1 contract design may proceed in parallel, but F0 closure requires reviewed evidence.
