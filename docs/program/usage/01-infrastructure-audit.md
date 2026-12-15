# 01 — Infrastructure audit

The program's state is a file, not a memory: `docs/program/status.json` carries the 44 phases, their dependencies, their
acceptance criteria and the evidence behind each one, and `scripts/program_status.py` refuses a file that contradicts
itself. Use this when you need to know what actually works before building on it.

## Template

```python
import json
import subprocess
import sys
from pathlib import Path

status = json.loads(Path("docs/program/status.json").read_text())
print(status["program"], "—", len(status["phases"]), "phases")

complete = [phase["id"] for phase in status["phases"] if phase["status"] == "complete"]
verified = sum(1 for phase in status["phases"] for item in phase["acceptance"] if item["verified"])
total = sum(len(phase["acceptance"]) for phase in status["phases"])
print(f"{len(complete)} complete, {verified}/{total} criteria verified")

# the file checks itself: dependency cycles, a complete phase carrying blockers, an unverified criterion with no reason
print(subprocess.run([sys.executable, "scripts/program_status.py", "--check"],
                     capture_output=True, text=True).stdout.strip())
```

**What to expect.** `PINNeAPPle program — 44 phases`, then how many phases are complete and the share of criteria
that carry evidence, then `STATUS OK: 44 phases, …`. A `--check` that exits non-zero is the point of the file: a phase
marked complete while a criterion is unverified, or a dependency that does not exist, stops the check.

## Where it lives

- `docs/program/status.json` — the state, with `file:line` evidence behind every verified criterion.
- `scripts/program_status.py --check` — the gate over that file.
- `docs/program/ROADMAP.md`, `docs/program/DUPLICATION.md`, `docs/program/UNWORKED_EVIDENCE.md` — the narrative, the
  eight duplications met while working the program and their verdicts, and the evidence for what is not yet worked.
- `scripts/program_report.py --out … --publish <site>` — the same state as a PDF.

## When you change a phase

Edit the phase in `status.json` (never regenerate it by scanning) and rerun the check; the report is generated from it,
so the PDF and the file cannot disagree.
