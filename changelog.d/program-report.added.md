- **`scripts/program_report.py` renders `docs/program/status.json` as a PDF**, through the library's own
  `pinneapple_tools.reporting.paperkit` rather than a second document pipeline. Every number in it is
  read or counted from the status file — the 44 phases with progress, the criteria still open per
  phase, the measured baseline — so the report cannot disagree with the file it summarises. It refuses
  to render a status file the gate rejects.
