# One command per job, so a contributor does not have to read the CI workflows to work locally.
#
#   make setup        create .venv and install the package with its test extras
#   make test         the fast suite: what has to pass before opening a pull request
#   make e2e          the blocking end-to-end tier (#37): ten flows, input to kept artifact
#   make test-full    everything, the same selection the full-suite workflow runs
#   make lint         the ruff selection the pre-push hook enforces, over the files the branch touches
#   make lint-backlog the whole tree under that same selection, as a statistic (a backlog, not a gate)
#   make gates        the repository's own checks: changelog, module reference, licensing, supply chain, compliance
#   make compliance   scan, provenance, commercial profile, SBOM and third-party registry, offline
#   make compliance-commercial  the stricter profile before a commercial release (EXTRAS=...)
#   make compliance-records     regenerate the compliance records (INVENTORY_PYTHON=... for the resolved set)
#   make compliance-scan        normalise a ScanCode run into docs/compliance/license_scan.json (SCANCODE_INPUT=...)
#   make compliance-release     the release blocker (EXTRA=commercial for a commercial release)
#   make compliance-audit       audit every repository in the workspace (ECOSYSTEM_ROOT=...)
#   make generated    reproduce the `generated` CI job locally (needs requirements-docs.txt)
#   make cost-table   remeasure the catalog cost table (#52, about two minutes) and refresh the module reference
#   make cost-gate    the cost regression gate (#53): measure again and fail if an operation got more expensive
#   make docs         regenerate the module reference and build the documentation site
#   make clean        remove build and cache output (keeps .venv)
#
# The Python is a variable so a contributor (or CI) can point at another interpreter:
#     make test PY=/usr/bin/python3
#
# Measured on an M-series laptop on 2026-11-21 with the development environment installed:
# `make test` 17-29 s (127 tests, depending on what the import cache holds), `make lint` 1-3 s (it grows with the size
# of the branch), `make gates` 5 s. The full suite is minutes, which is why it is a separate target.

PY ?= .venv/bin/python
PIP ?= $(PY) -m pip
# Point this at the CPU wheel on a machine without a GPU, or in a container, to avoid the CUDA build of torch:
#     make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu
TORCH_INDEX ?=
# The interpreter whose installed set is the resolvable dependency closure for the inventory/SBOM. A dedicated
# environment with the extras installed gives a fuller SBOM; the default is the development interpreter.
INVENTORY_PYTHON ?=
# Where the ScanCode JSON (one file or a directory of shards) is; `make compliance-scan` normalises it.
SCANCODE_INPUT ?=
# Extras a commercial artifact installs, for `make compliance-commercial` and `make compliance-release`.
EXTRAS ?=
# The workspace whose sibling repositories `make compliance-audit` walks.
ECOSYSTEM_ROOT ?= ..

# The fast suite: the tests that answer "is this checkout working" -- the public surface, the front door, the
# documentation that is executed, the changelog and licensing rules, the module reference scripts. Anything that
# trains a network, renders, or needs an external solver is deliberately not here; it belongs to test-full.
FAST = tests/test_public_api.py tests/test_front_door.py tests/test_onboarding.py \
       tests/test_agents_md.py tests/test_changelog_fragments.py tests/test_licensing_policy.py \
       tests/test_stability.py tests/test_solve_guide.py tests/test_dev_environment.py \
       tests/test_turntable.py tests/test_supply_chain_audit.py

.PHONY: help setup test e2e test-full lint lint-backlog gates audit compliance compliance-commercial \
        compliance-records compliance-scan compliance-release compliance-audit generated cost-table cost-gate docs clean

help:
	@grep -E '^[a-z-]+:' $(MAKEFILE_LIST) | grep -v '^\.' | awk -F: '{printf "  make %-13s\n", $$1}'

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(if $(TORCH_INDEX),$(PIP) install "torch>=2.2" --index-url $(TORCH_INDEX),)
	$(PIP) install -e ".[dev]"
	@echo "Ready. Activate with: source .venv/bin/activate"

test:
	$(PY) -m pytest $(FAST) -q -p no:warnings

# The blocking end-to-end tier (#37): ten flows from an input a user has to an artifact they keep, through the
# public API only. Each flow carries its own wall-clock budget and the ten budgets sum to under ten minutes, which
# is what makes this a tier that can block a merge. Measured at about 5 s together on an M-series laptop.
e2e:
	$(PY) -m pytest tests/e2e -q -p no:warnings

test-full:
	$(PY) -m pytest tests/ -q --continue-on-collection-errors -p no:warnings

# The same selection .github/workflows/tests.yml runs. E9 is what ruff reports when the file does not parse
# (syntax error, undefined name in a comprehension scope), which is worth failing on and passes today.
# Exactly what the pre-push hook runs: `[tool.ruff.lint]` from pyproject.toml -- E, F, I, B and UP -- over the files
# this branch touches. Both now call `scripts/local_gate.sh`, so a green `make lint` is what the push will demand and a
# red one is visible before the push. Before this target changed, `make lint` was E9 over the whole tree: a branch could
# lint green here and fail the hook on import order, an unused import or a `from __future__` in the wrong place --
# which is exactly what happened on 03/12/2026, with 125 findings and 89 of them already on `main`.
lint:
	PY="$(PY)" ./scripts/local_gate.sh --lint-only

# The same selection over the whole tree: ~9,700 findings today, mostly UP006/UP045 (typing to builtin generics) and
# I001 (import order). Printing it as a statistic is the honest shape for a backlog nobody can burn in one commit --
# `make lint` is the gate, and it only asks the files a branch changes to be clean.
lint-backlog:
	@$(PY) -m ruff check . --no-cache --statistics | head -30
	@echo "Backlog, not a gate: 'make lint' is the gate, and it lints what the branch touches."

gates:
	$(PY) scripts/changelog.py check
	$(PY) scripts/reference/build.py --check
	$(PY) scripts/licensing/dependency_licenses.py --fail-on-copyleft
	$(PY) scripts/licensing/supply_chain.py --check
	$(PY) scripts/compliance/gate.py --check $(if $(INVENTORY_PYTHON),--python $(INVENTORY_PYTHON),)

# F0-F6: the compliance gate over the committed records, offline. It reads the licence scan, the provenance
# registry, the commercial profile, the SBOMs and the third-party registry; nothing here needs the network.
compliance:
	$(PY) scripts/compliance/gate.py --check $(if $(INVENTORY_PYTHON),--python $(INVENTORY_PYTHON),)

# The stricter profile for a commercial artifact: the interpreter must not have a conditional/blocked component
# installed and every extra in EXTRAS must be commercial-ready.
compliance-commercial:
	$(PY) scripts/compliance/gate.py --check --commercial --extras "$(EXTRAS)" $(if $(INVENTORY_PYTHON),--python $(INVENTORY_PYTHON),)

# Regenerate the records from the tree and from INVENTORY_PYTHON's installed set. The scan is separate because
# ScanCode is an external, slow dependency: run it, then `make compliance-scan SCANCODE_INPUT=...`.
compliance-records:
	$(PY) scripts/compliance/inventory.py $(if $(INVENTORY_PYTHON),--python $(INVENTORY_PYTHON),) --write
	$(PY) scripts/compliance/provenance.py --write
	$(PY) scripts/compliance/commercial_profile.py $(if $(INVENTORY_PYTHON),--python $(INVENTORY_PYTHON),) --write
	$(PY) scripts/compliance/sbom.py $(if $(INVENTORY_PYTHON),--python $(INVENTORY_PYTHON),) --write
	$(PY) scripts/compliance/third_party.py --write

compliance-scan:
	@test -n "$(SCANCODE_INPUT)" || { echo "set SCANCODE_INPUT=<scancode JSON file or shard directory>"; exit 1; }
	$(PY) scripts/compliance/scan_report.py --scancode "$(SCANCODE_INPUT)" --write --check

# Refuse the tag: a missing/invalid SBOM, an untriaged blocked finding, a provenance problem, or a commercial
# artifact carrying a conditional/blocked component.
compliance-release:
	$(PY) scripts/compliance/release_gate.py $(if $(filter commercial,$(EXTRA)),--commercial --extras "$(EXTRAS)",) $(if $(INVENTORY_PYTHON),--python $(INVENTORY_PYTHON),)

# F8: the same checks over every repository in the workspace (read-only for the siblings).
compliance-audit:
	$(PY) scripts/compliance/audit_ecosystem.py --root "$(ECOSYSTEM_ROOT)" --write

# #96: the dependency and licence audit on its own -- the floors every declaration promises are tested
# (constraints/floors.txt, installed by .github/workflows/floors.yml) and the licence of each one is on record.
audit:
	$(PY) scripts/licensing/supply_chain.py --check

# #964: the `generated` CI job, in this checkout. Its last step needs the docs toolchain, and nothing said so: this
# target checks the toolchain first and names the install command instead of failing with ModuleNotFoundError.
generated:
	$(PY) scripts/check_generated.py $(if $(SKIP_DOCS),--skip-docs,)

# #52: measure the cost of every catalog method that has a probe, then refresh the module reference for the file's
# own page. About two minutes; the table records the machine, so it belongs on the machine that produced the baseline
# in pinneapple_catalog/method_costs_baseline.json.
cost-table:
	$(PY) scripts/measure_method_costs.py
	$(PY) scripts/reference/build.py

# #53: the regression gate. FLOPs strictly (5 %), time and memory loosely (50 %), on this machine only. `make
# cost-gate` measures everything; `make cost-gate ONLY="S9 S19"` checks a couple of methods in seconds. This is the
# local stand-in for the CI job the repository cannot run while GitHub Actions is off for billing.
cost-gate:
	$(PY) scripts/measure_method_costs.py --gate $(if $(ONLY),--only $(ONLY),)

docs:
	@$(PY) -c "import mkdocs" 2>/dev/null || \
	  { echo "mkdocs is not installed: $(PIP) install -r requirements-docs.txt"; exit 1; }
	$(PY) scripts/reference/build.py
	$(PY) -m mkdocs build --clean

clean:
	rm -rf .pytest_cache build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
