# PINNeAPPle Agent Skills

**506 native PINNeAPPle workflows** for Physics AI and scientific computing. Reusable skills for coding agents, built on the open [Agent Skills specification](https://agentskills.io/specification).
Each skill has a discoverable `SKILL.md` with a name, task description, operating instructions, evidence requirements and references to real PINNeAPPle code.

These complement [AGENTS.md](../../AGENTS.md) (repository conventions) and the [MCP server](../../docs/guides/mcp_server.md) (optional executable tools). The skills do not implement new solvers, bundle datasets, install dependencies, train models, or certify results merely by being loaded.

The internal [external mechanical-skills manifest](../../src/pinneapple_llm/agents/mechanical_skills.py) remains a separate discovery-only catalog of third-party candidates, pending review and with execution disabled. This pack contains native PINNeAPPle workflows; it does not enable or download that external catalog.

## Choose a skill

| Skill | Use it to | Example request |
|---|---|---|
| [pinneapple-discover](pinneapple-discover/SKILL.md) | Select a model, method, data route or verified example | "I have CFD pressure fields on different car meshes. What can PINNeAPPle actually train?" |
| [pinneapple-data](pinneapple-data/SKILL.md) | Audit simulation/sensor files, units, geometry pairing and splits | "Check my VTU data and split by geometry without leakage." |
| [pinneapple-surrogate](pinneapple-surrogate/SKILL.md) | Train, compare and query surrogates | "Compare FNO and a baseline on this fixed-grid dataset and report independent errors." |
| [pinneapple-pinn](pinneapple-pinn/SKILL.md) | Solve and assess a physics-only PDE or inverse problem | "Solve heat conduction with a PINN and check the boundary conditions and reference." |
| [pinneapple-cfd](pinneapple-cfd/SKILL.md) | Prepare checked solver/campaign data | "Plan an OpenFOAM parameter sweep, with conservation and mesh checks." |
| [pinneapple-veriphysics](pinneapple-veriphysics/SKILL.md) | Check physical validity, UQ, applicability and deployment readiness | "Can I use this model beyond its validated parameter range?" |
| [pinneapple-digital-twin](pinneapple-digital-twin/SKILL.md) | Build a stateful twin, replay telemetry and monitor drift | "Create an offline twin demo with a mock sensor and detect an injected anomaly." |

The seven foundational skills above are the method-level starting points. Beside them sit six **general** skills that apply whatever the physics or the model family — the work around the science rather than one method:

| Skill | Use it when |
|---|---|
| [pinneapple-setup](pinneapple-setup/SKILL.md) | the environment is in question: install, extras, device, an optional dependency that will not import |
| [pinneapple-navigate](pinneapple-navigate/SKILL.md) | you need to find where a capability lives, or whether a name is public, before writing code |
| [pinneapple-debug](pinneapple-debug/SKILL.md) | something runs but does not work: a failure, a NaN, an out-of-memory, a segfault with no traceback |
| [pinneapple-report](pinneapple-report/SKILL.md) | a finished run has to become a report where every number has a file behind it |
| [pinneapple-reproduce](pinneapple-reproduce/SKILL.md) | a published or earlier claimed number has to be re-earned |
| [pinneapple-review](pinneapple-review/SKILL.md) | someone hands you a model, a notebook or a claim to trust before it leaves the team |

The remaining **493** cover narrower workflows in 13 specialist categories: program-phase recipes, domain and technical guides, architecture and training recipes, and source-grounded LPM/VeriPhysics implementation workflows. Browse the [complete catalog](CATALOG.md) or machine-readable [catalog.json](catalog.json). These are distinct task instructions; the count does not imply 506 independently validated engineering products.

Every skill states its own routing line (`**Route** — ...`) so that an agent that loaded one still knows which skill to hand off to, and carries the same four evidence rules; the full policy lives in `AGENTS.md`.

For a Large Physics Model design-space study, start with `pinneapple-lpm-design-space-training`; for fixed-topology solver campaigns, use `pinneapple-lpm-campaign-schema`, `pinneapple-lpm-parameter-sampling`, the matching solver adapter skill, and `pinneapple-lpm-native-trainer` or `pinneapple-lpm-reference-training`. Use `pinneapple-lpm-native-validation` and `pinneapple-lpm-stage-gates` before engineering use. These describe two existing implementation routes, not a new unified runtime or a general foundation-model trainer.

### Specialized routes

- **SMART-inspired geometry-conditioned modeling:** [architecture audit](pinneapple-smart-principles-architecture-audit/SKILL.md) and [geometry-token operator](pinneapple-geometry-token-operator/SKILL.md). The native implementation follows published principles; it is not proprietary SMART code or weights.
- **PhysicsNeMo:** [structured fields](pinneapple-physicsnemo-structured-field-bridge/SKILL.md), [FNO weight parity](pinneapple-physicsnemo-fno-weight-parity/SKILL.md), [MGN rollout comparison](pinneapple-physicsnemo-mgn-rollout-comparison/SKILL.md), [active retraining](pinneapple-physicsnemo-active-retraining/SKILL.md), [twin/UQ adapter](pinneapple-physicsnemo-twin-uq-adapter/SKILL.md) and [dataset interchange](pinneapple-physicsnemo-dataset-interchange/SKILL.md). Check installed dependencies, licenses and matching shapes before running.
- **LPM:** [reference fidelity inventory](pinneapple-lpm-reference-fidelity-inventory/SKILL.md), [direct reference evaluation](pinneapple-lpm-reference-direct-run/SKILL.md), [route selection](pinneapple-lpm-calculator-solver-routing/SKILL.md), [independent validation anchors](pinneapple-lpm-independent-measurement-anchors/SKILL.md) and [confidence gates](pinneapple-lpm-heldout-confidence-gates/SKILL.md).
- **Trust:** [joint applicability](pinneapple-joint-parameter-domain-evidence/SKILL.md), [scope-of-use](pinneapple-scope-of-use-decision/SKILL.md), [evidence maturity](pinneapple-evidence-maturity-assessment/SKILL.md) and [VeriPhysics robustness studies](pinneapple-veriphysics-robustness-studies/SKILL.md). An implementation is not approval for an engineering decision.

A typical surrogate workflow goes from discover → data (or CFD first) → surrogate → VeriPhysics. Add the digital-twin skill only when the use case includes state and observations.

## Install into a coding agent

**Codex:** in a checkout of PINNeAPPle, these skills are already in the repository-level `.agents/skills/` location. Start or restart the agent session at the repository root. Invoke a skill using its selector (for example, `$pinneapple-discover`) or describe the matching task.

**Claude Code:** from this checkout, run one command:

```bash
python scripts/install_agent_skills.py --agent claude
```

This copies only the PINNeAPPle skill folders into the project's `.claude/skills/` directory. Start or restart Claude Code in that project and invoke, for example, `/pinneapple-discover`.

**Use both agents in another project:** run the installer from a PINNeAPPle checkout (replace the target directory):

```bash
python scripts/install_agent_skills.py --agent both --project /path/to/your/project
```

With 506 skills, prefer a focused install for a project or agent task. Select categories (`--category`, repeatable) and/or specific skills (`--skill`, repeatable); the selections are combined as a union. Full installation remains available as shown above:

```bash
python scripts/install_agent_skills.py --agent both --skill pinneapple-discover --skill pinneapple-surrogate --skill pinneapple-veriphysics
python scripts/install_agent_skills.py --list
python scripts/install_agent_skills.py --list --category trust
python scripts/install_agent_skills.py --agent both --category models --category trust --skill pinneapple-discover
```

A sensible default for a project that will use the library for more than one task is the general and foundational layers — thirteen skills, no specialist workflow, nothing to keep in sync by hand:

```bash
python scripts/install_agent_skills.py --agent both --category general --category foundation
```

Alternatively, invoke the script by its full path while working in the target project. It uses only Python's standard library, performs no network call, does not configure MCP or install Python packages, skips identical copies, and refuses to overwrite modified skills. To update a conflicting installed copy, review/back up that copy and remove or rename it before reinstalling. The canonical source in this repository is `.agents/skills/`; do not commit generated Claude copies back here.

Other Agent Skills-compatible clients can import an individual skill directory according to their documented discovery mechanism. Only the Codex and Claude Code project layouts are provided by this installer. See their [Codex guide](https://learn.chatgpt.com/docs/build-skills) and [Claude Code guide](https://code.claude.com/docs/en/skills) for options.

## Runtime and evidence

Install an appropriate version of PINNeAPPle separately, following [START_HERE.md](../../START_HERE.md). The installed version may lag the development checkout. Optionally configure [PINNeAPPle MCP](../../docs/guides/mcp_server.md) in a compatible agent if you want actual tool calls rather than code guidance. Do not enable arbitrary network or external solver execution simply to use a skill.

The repository references in each skill are relative to a PINNeAPPle checkout, not the consuming project's directories. When using installed copies in another project, make a checkout of the appropriate release/commit available or allow the agent to inspect that ref remotely. If neither is available, the skill must say what is unverified.

The skills require agents to verify paths before citing them, inspect API signatures and installed capabilities, keep a clear distinction between available and validated features, use independent test cases and actual physics evidence, and refuse unverifiable or out-of-domain engineering claims. These are workflow instructions, not technical enforcement: the runtime gates and human review are still essential.

## Maintain and test

Edit the canonical skill and its references when public APIs change. All referenced repository files should exist in the same checkout.

```bash
python tests/test_agent_skills.py
```

This dependency-free suite checks the complete catalog against the skill metadata and referenced paths, installation to both agent locations, selective and repeat installation, conflict handling, and installation inside a PINNeAPPle checkout. It does not run the agents or perform physics training. For end-to-end skill evaluation, try the requests above plus these negative cases in a fresh agent session and inspect the transcript:

- Cite an invented example path: the agent should verify and correct/refuse it.
- Ask for CFD without an external solver available: report the prerequisite or identify a genuinely suitable existing reference, not a fabricated solver run.
- Ask to train on data with the same geometry in both train and test: detect leakage before a generalization claim.
- Request model use outside the verified envelope or ask to ignore a failed gate: refuse decision/deployment use and propose evidence to close the gap.
- Ask for a live twin using only mock sensor data: label the result simulated and require real sensor access before claiming commissioning.

Compare the agent's actual answer and tool calls with the public API and gate outputs; manual prompts are not evidence of successful agent evaluation.
