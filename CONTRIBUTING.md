# Contributing to PINNeAPPle

Thanks for taking the time to contribute!

**First visit?** Start with the [10-step walkthrough](docs/program/walkthrough/README.md)
([PDF](docs/program/walkthrough/PINNeAPPle-walkthrough.pdf), [Python scripts](docs/program/walkthrough/PINNeAPPle-walkthrough-code.zip?raw=true)).
Then use the [Contributor Hub](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3759) to find a small task, read and comment on the original issue before starting, fork the repository,
and follow the [development setup](#development-setup). The [full issue tracker](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues) remains available for the complete roadmap. The [module map](docs/architecture/module_map.md)
and [src/](src/) explain where to find the code. For a small first local check, run
`python -m pytest -q tests/test_walkthrough_assets.py tests/test_module_map.py` after installation.

## Finding your place in the repository

- **New to the library?** Use the Contributor Hub rather than scanning the entire backlog. The hub has a curated selection, links by topic and tasks that already have contributors working on them.
- **Ready to contribute?** Work in a fork from current `main` and open PRs against `main`. Check the original issue's current conversation and PR links; a good-first-issue label is not a reservation.
- **Looking at old branches?** The [branch inventory](docs/community/BRANCH_INVENTORY.md) explains the historical branch families and records a snapshot of their ancestry relative to main. No historical branch needs to be cloned to make a first contribution. Use the live [branch list](https://github.com/PINNeAPPle-Labs/PINNeAPPle/branches) for current refs.

## Reporting bugs and requesting features
Open an issue in the [issue tracker](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues) using the bug report or
feature request template. For a bug, include the PINNeAPPle version (`python -c "import pinneapple; print(pinneapple.__version__)"`),
your Python and PyTorch versions, a minimal script that reproduces the problem, and the full error message.
Security problems must not be reported in public issues: follow [SECURITY.md](SECURITY.md).

## Getting help
Ask usage questions in the [issue tracker](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues). The documentation is at
<https://pinneapple-labs.github.io/PINNeAPPle/>, and runnable examples are in [`examples/`](examples/).

## Code of conduct
Everyone taking part in this project is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Governance

### Who reviews
Pull requests are reviewed by maintainers of the [PINNeAPPle-Labs](https://github.com/PINNeAPPle-Labs) organization
(members with write access to this repository). Anyone may comment on issues and pull requests; only maintainers merge
to the default branch. At least one maintainer approval is required before merge. Release, security, and large
API or behavior changes may need a second maintainer look.

Code of Conduct reports are handled by the same maintainers, as described in [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

### Response times (best effort)
We are a small team and cannot guarantee SLAs, but we aim for:

| Kind of request | Target first response |
|---|---|
| Security vulnerability ([SECURITY.md](SECURITY.md)) | Within 2 business days |
| Bug reports and feature requests | Within 1 week |
| Pull requests | Initial review within 2 weeks |

Silence longer than this does not mean rejection — please bump the thread or open a discussion issue if you are blocked.

### Becoming a maintainer
There is no application form. Maintainers are invited when someone has shown sustained, high-quality contributions
(issues, pull requests, reviews, documentation) and works well with the community under the Code of Conduct.
Existing maintainers decide by consensus whether to extend write access. Invitations are occasional and depend on
project needs, not on a fixed schedule or quota.

## Development setup

One command, then one command to know the checkout works:

```bash
make setup    # .venv with the package installed in editable mode and the [dev] extras
make test     # the fast suite, ~20 s on a laptop
```

`make` on its own lists the targets. Each target is one job, and each is what CI runs, so a green `make test`
locally means the same thing as a green workflow:

| Command | What it does | Time |
|---|---|---|
| `make setup` | `python3 -m venv .venv`, then `pip install -e ".[dev]"` | a few minutes, once |
| `make test` | the fast suite: public surface, front door, executed documentation, changelog and licensing rules, the module reference scripts | ~20 s |
| `make test-full` | `tests/`, the same selection the full-suite workflow runs | minutes |
| `make lint` | the ruff selection the pre-push hook enforces (`E`, `F`, `I`, `B`, `UP` from `pyproject.toml`) over the files the branch touches | 1-3 s |
| `make lint-backlog` | the same selection over the whole tree, as a statistic (~9,700 findings) | ~2 s |
| `make gates` | `scripts/changelog.py check`, `scripts/reference/build.py --check`, the licensing check, the supply-chain audit (`make audit`) | ~6 s |
| `make generated` | every step of the `generated` workflow job: hub index check, flow and Studio coverage, the docs build (needs `pip install -r requirements-docs.txt`; `make generated SKIP_DOCS=1` runs the rest without it) | seconds to minutes |
| `make docs` | regenerate the module reference and build the site (needs `pip install -r requirements-docs.txt`) | minutes |
| `make clean` | build and cache output, keeping `.venv` | — |

The commands the targets wrap are the ones below; use them directly if you prefer, or if your platform has no
`make`. Point the targets at another interpreter with `make test PY=/usr/bin/python3`, and at the CPU wheel of
torch with `make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu`.

A dev container is defined in [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json): open the
repository in a codespace, or in VS Code with the Dev Containers extension, and it runs `make setup` for you.

### Without make

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e ".[dev]"
```

## Running tests

```bash
make test      # the fast suite, the list below
make e2e       # the blocking end-to-end tier: ten flows, input to kept artifact (#37)
pytest tests/  # everything
```

```bash
pytest tests/test_public_api.py tests/test_front_door.py tests/test_onboarding.py \
       tests/test_agents_md.py tests/test_changelog_fragments.py tests/test_licensing_policy.py \
       tests/test_stability.py tests/test_solve_guide.py tests/test_dev_environment.py \
       tests/test_turntable.py tests/test_supply_chain_audit.py -q
```

The fast suite is deliberately short: anything that trains a network, renders an image or needs an external solver
belongs to `make test-full`, so the answer to "can I open a pull request" arrives in under a minute.

`make e2e` (`tests/e2e/`) asks a different question: not "is this function right" but "does the product work", from a
problem, an equation in a text, a parameter space or a plant record to a number or a file a user keeps. Each of the ten
flows carries its own wall-clock budget and the ten budgets sum to under ten minutes, which is what lets the tier block
a merge; the measured time is about five seconds. Touch the public API of something a flow uses and run it — the tier
exists because a flow that stops working rarely breaks a unit test.

## Lint / format

```bash
make lint            # the pre-push hook's selection, over the files your branch touches: expected to pass
make lint-backlog    # the same selection over the whole tree, currently ~9,700 findings
ruff format <files>  # a file you changed; there is no repository-wide format pass in CI
```

`[tool.ruff.lint]` in `pyproject.toml` selects `E`, `F`, `I`, `B` and `UP`, and the tree does not satisfy that
selection yet — mostly `UP006`/`UP045` (typing to builtin generics) and `I001` (import order). It is a backlog to burn
down one rule at a time, not a whole-tree gate. What *is* a gate is the branch: `make lint` and the pre-push hook are
the same script (`scripts/local_gate.sh --lint-only`), so the rules apply to every file you change, inherited debt
included. A file you touch has to be clean even if it was not before — which is how the backlog shrinks without anyone
scheduling it. `git push --no-verify` skips the hook, and the pull request then says why.

## Where code goes
Reusable logic goes in the library; apps and examples only compose library calls. Physics, numerics, geometry,
data processing, metrics, plotting helpers, trust checks, IO, solvers and training loops belong in a `pinneapple*`
package, with a public API, docstrings and tests (against an independent reference when the code is numerical), so
users get them with `pip install pinneapple`. `apps/` keeps only glue (FastAPI routes, request schemas, HTML/JS,
deploy files) and `examples/` only the narrative of the example. `python scripts/check_app_helpers.py` (run in CI by
`tests/test_app_helpers.py`) fails on a new local helper module in `apps/` or `examples/`, or on a new local copy of a
helper the library already has; [docs/dev/LIBRARY_CONSOLIDATION.md](docs/dev/LIBRARY_CONSOLIDATION.md) is the
inventory of what is being moved.

Before writing a new module, run the admission test in [The seven planes](docs/architecture/seven_planes.md): name
the plane the code strengthens and the plane it depends on. If it needs accounts, billing, tenant data or a UI, it
belongs in the product repository, not the core. A public namespace is added only through
[docs/architecture/public_namespace.md](docs/architecture/public_namespace.md), which also records which names exist
today.

## Core and experimental
The **core** (`pinneapple_stability.CORE` and `CORE_PP`) is covered by semantic versioning. Do not break a core name.
To rename one, keep the old name working with a deprecation warning for at least one minor release. Everything else is
**experimental**: it is kept and developed, but carries no compatibility promise. An experimental module is promoted to
the core when it is fully tested and used. See [docs/api_stability.md](docs/api_stability.md).

## Pull requests
- Keep changes focused and well-scoped
- Add or update tests when possible
- Update docs/examples if behavior changes
- Do not commit generated files (`data/web/hub/index.json`, `docs/flow_studio/COVERAGE.md`,
  `docs/flow_studio/EXAMPLES_AS_FLOWS.md`): they are git-ignored and built where they are used. The commands that
  build them locally, and what is committed instead, are in [AGENTS.md](AGENTS.md#generated-files).

### The module reference

`docs/org/reference/` (published under `/PINNeAPPle/org/reference/`) is generated from the source, and it is
committed. Two commands, and CI runs both:

```bash
python scripts/reference/run_examples.py           # only when you changed a curated example
python scripts/reference/build.py                 # after any change to a public signature
```

A pull request that changes a public class, function or module and does not rebuild the reference fails the
`Module reference` workflow with the list of stale files and the command to run. A pull request that breaks a
curated example fails the same workflow, naming the example. Use `--check` on either script to verify without
writing anything:

```bash
python scripts/reference/build.py --check
python scripts/reference/run_examples.py --check [package ...]
```

### The method-status snapshot

`src/pinneapple_catalog/method_status.json` is generated by scanning the test suites, and two readers treat it as a
contract: the `PC901` rule of `pinneapple_check` (a model whose method is not validated) and the fixtures in
`examples/physics_check/fail`. Refresh it in one commit, with the pages it feeds and the fixtures it moves:

```bash
python scripts/build_method_status.py --public --markdown   # the snapshot and the two pages it renders
python scripts/build_method_status.py --check              # what a fresh scan says that the snapshot does not
```

`--check` exits 1 on drift and prints the status changes, the tests newly credited or no longer credited, and the
command that refreshes it. `--report` prints the same and exits 0, which is what the CI step does: the divergence
is visible while it is small, instead of arriving as a red build for whoever regenerates the file.

## Licensing and compliance

Apache-2.0, no CLA and no required DCO sign-off: a contribution is accepted under the licence the project ships
under. GPL code is never copied into this repository, only the idea; an adapted file gets an entry in `NOTICE`; and
a new dependency is permissive unless its copyleft licence was decided in [`docs/licensing.md`](docs/licensing.md)
first. Details, and the command that prints the licence of every declared dependency, are in that page.

The formal policy and its acceptance criteria are [`docs/compliance/POLICY.md`](docs/compliance/POLICY.md). A
contribution is accepted only when it satisfies them:

- **own work or compatible licence** — permissive, or a copyleft decision already recorded; GPL/AGPL code is never
  copied. A method may be reimplemented from a paper, an expression may not be copied from another program;
- **adapted material** names source, URL, commit, copyright and licence in `NOTICE`, and adds the ledger entry
  (`docs/dev/rea_harvest/ledger.json`) and the curated record
  (`docs/compliance/scientific_implementations.json`);
- **a new dependency** has a tested floor, a licence on record (`python scripts/licensing/supply_chain.py --record`,
  in an interpreter that has it installed) and a verdict in `docs/compliance/commercial_profile.json` — an
  unknown or unobserved licence cannot enter a commercial-ready extra;
- **a new scientific implementation** states its source (paper/repository/commit) in the pull request; a
  reimplementation says so and is recorded in the provenance registry;
- **the compliance gate passes**: `make compliance` (scan, provenance, commercial profile, SBOM, supply chain).
  `make compliance-commercial` is the stricter profile used before a commercial release.

The policy's commercial boundary is part of the acceptance criteria: a GPL/AGPL dependency is allowed only as an
optional extra that is imported lazily and never bundled; Noether (ENPL) and the AB-UPT weights (CC-BY-NC) are
research-only and blocked when `PINNEAPPLE_COMMERCIAL_MODE=1`.

## Changelog
Every user-visible change (new feature, bug fix, behavior change, removal) needs one entry, in the same pull
request, as a **new file in [`changelog.d/`](changelog.d/README.md)**: `<slug>.<category>.md`, with category
`security`, `added`, `changed`, `fixed`, `removed`, `documentation` or `known-issues`, holding the entry exactly as
it would appear under that heading. Do not edit `CHANGELOG.md` in a pull request: with many pull requests open, every
merge made all the others conflict on its Unreleased section. While the major version is 0, start any breaking or
behavior-changing entry with **Breaking:** or **Behavior:**. `python scripts/changelog.py check` validates the
fragments and `python scripts/changelog.py render` shows the Unreleased section as it will be released. Purely
internal changes (refactors, test-only, CI) do not need an entry.

## Releasing (maintainers)
1. Run `python scripts/changelog.py release x.y.z`: it moves the `[Unreleased]` entries and every `changelog.d/` fragment
   under `## [x.y.z] - YYYY-MM-DD` and deletes the fragments. Then update the compare links at the bottom.
2. Bump the version in `pyproject.toml`, `CITATION.cff` and `src/pinneapple/__init__.py` (`__version__`, a separate copy).
3. Tag the release commit `vx.y.z` and push the tag. The `Release to PyPI` workflow checks that the tag, `pyproject.toml`,
   `CITATION.cff`, `pinneapple.__version__` and the changelog agree (`python scripts/check_release_version.py vx.y.z` runs the
   same check locally), builds, and publishes through PyPI Trusted Publishing. One-time setup: add the publisher on PyPI
   (workflow `release.yml`, environment `pypi`) and create the `pypi` environment on GitHub. Never upload by hand.

## Commit style
We recommend Conventional Commits (optional), e.g.:
- feat: add shard-aware iterator
- fix: correct zarr cache eviction
- docs: improve README examples

## Development history and internal engineering notes
[`docs/dev/ROADMAP_PHYSICS_AI_HUB.md`](docs/dev/ROADMAP_PHYSICS_AI_HUB.md) and
[`docs/dev/AUDIT_REPORT.md`](docs/dev/AUDIT_REPORT.md) are internal engineering
notes kept for historical context: a running roadmap and an audit log written
during development sessions. They are not polished, curated documentation —
expect first-person session narration, in-progress task tracking, and
references to work that may since have changed — but they're useful if you
want the backstory on why a design decision was made or what's already been
tried. For current, user-facing documentation see the [`docs/`](docs/)
directory and [`README.md`](README.md).
