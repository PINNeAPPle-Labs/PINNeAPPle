# Legal review queue

These are the items the compliance program cannot decide by itself. The rights holder recorded an interim policy
in [`INTERIM_LICENSING_POLICY.md`](INTERIM_LICENSING_POLICY.md): GPL permits commercial **execution**, while
**distribution** of a combined program is the constrained operation. The automated gates keep the components
conditional, never let a commercial artifact bundle them, and this page records the facts a lawyer needs and the
questions that remain open. It is not a legal opinion.

## 1. JAX-Fluids — GPL-3.0-only

**How it reaches the process.** Optional separate research install pinned to `b9774a1` in `constraints/jaxfluids-research.txt`; the import
is inside the backend function, never at module import. When a user calls the backend, the package is imported into
the same Python process as PINNeAPPle.

**Current control.** Commercial profile: `conditional`; the solver is never installed by a commercial artifact and
the release gate refuses an artifact that pulls it. No JAX-Fluids code is copied or vendored.

**Questions for counsel.**

1. Does importing an unmodified GPL-3.0 Python package into the same interpreter, at the user's request, create a
   derivative work of PINNeAPPle or only a combined program at runtime?
2. If it creates a combined program, does distributing a container or wheel that installs the extra trigger GPL
   obligations over PINNeAPPle's own code?
3. Is the current "user installs it, never bundled" boundary sufficient for a commercial SaaS that lets a customer
   enable the backend?

**Recommended interim position.** Keep it optional and never bundle it; a commercial deployment that needs
JAX-Fluids should run it in a separate service or obtain a GPL-compatible distribution decision first.

## 2. OpenFOAM and CalculiX — GPL-3.0-or-later / GPL-2.0-or-later

**How they reach the process.** Through `ExternalSolver` adapters that write case files, invoke a separate
executable (`foamRun`, `simpleFoam`, `interFoam`, `blockMesh`, `ccx`) with `subprocess`, and read the result files.
The executables are installed by the customer or in a container the customer provides; PINNeAPPle does not copy or
link their code. The case decks and result files are data.

**Current control.** Commercial profile: `conditional`; no solver binary is bundled; the release gate checks that
the adapters keep their licence requirement and process boundary.

**Questions for counsel.**

1. Confirm that invoking an unmodified GPL executable as a separate process, with file-based communication, is
   mere aggregation and does not make PINNeAPPle a derivative work.
2. Does shipping a container image that includes OpenFOAM/CalculiX, even when the API only calls it, change that
   answer? (The current images do **not** include them; `INSTALL_CALCULIX=0` by default.)
3. Do the generated case files or result files inherit any GPL obligation? The project treats them as data.

**Recommended interim position.** Keep both as separately installed executables, never in a commercial image;
document the customer's own installation. If a bundled image is required, obtain a written opinion or a commercial
agreement from the rightsholders first.

## 3. What would close these items

- a written opinion covering the two fact patterns above, or
- a commercial licence/exception from the rightsholders, recorded in `exceptions.json` with its scope.

Until then, `commercial_profile.json` keeps both conditional and the release gate refuses a commercial artifact
that installs either one. The decision is recorded here, not assumed by a script.
