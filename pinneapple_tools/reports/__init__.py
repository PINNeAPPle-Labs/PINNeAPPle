"""Documents built from the evidence record.

:mod:`~pinneapple_tools.reports.case_study` turns an experiment or flow-run record into the write-up a reader outside
the project reads — Problem, Approach, What worked and what did not, Outcome — with every number carrying the field it
was read from (#1458).

The rendering of a technical document already lives next door in :mod:`pinneapple_tools.reporting.datasheet`
(Markdown, HTML and PDF from the same blocks), so this package is about the narrative and its discipline, not about
fonts.
"""
from __future__ import annotations

from .case_study import (
    SCHEMA,
    CaseStudy,
    CaseStudyError,
    Citation,
    Evidence,
    case_study,
    render_markdown,
)

__all__ = ["SCHEMA", "CaseStudy", "CaseStudyError", "Citation", "Evidence", "case_study", "render_markdown"]
