"""GET /api/studio/pcv332?stuck_pct=52&step_pct=18&liquid_pct=30 or render(from_prompt(...))."""
import json
from pathlib import Path

from fastapi import Query
from fastapi.responses import HTMLResponse


def render(result: dict) -> str:
    """Produce a self-contained replay for the browser."""
    payload = json.dumps(result, allow_nan=False).replace("<", r"\u003c")
    return Path(__file__).with_suffix(".html").read_text(encoding="utf8").replace(
        "__SCENARIO__", payload
    )


def replay(
    stuck_pct: float = Query(52, ge=0, le=100),
    step_pct: float = Query(18, ge=0, le=50),
    liquid_pct: float = Query(30, ge=0, le=50),
) -> HTMLResponse:
    from pinneapple_systems.digital_twin.pcv332 import simulate

    return HTMLResponse(render(simulate(stuck_pct, step_pct, liquid_pct)))
