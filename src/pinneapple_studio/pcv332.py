"""GET /api/studio/pcv332?stuck_pct=52&step_pct=18&liquid_pct=30 or render(from_prompt(...))."""
import json
import secrets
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

    page = render(simulate(stuck_pct, step_pct, liquid_pct))
    return study_page(page)


def study_page(page: str) -> HTMLResponse:
    nonce = secrets.token_urlsafe(24)
    for tag in ("script", "style"):
        page = page.replace(f"<{tag}>", f'<{tag} nonce="{nonce}">')
    return HTMLResponse(page, headers={
        "X-Frame-Options": "SAMEORIGIN",
        "Content-Security-Policy": (
            "default-src 'none'; frame-ancestors 'self'; base-uri 'none'; form-action 'none'; "
            f"script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'"
        ),
        "Cache-Control": "no-store",
    })


def options() -> dict:
    import os

    return {"model": os.getenv("PINNEAPPLE_PCV_OLLAMA_MODEL", "").strip()}


def _local(text: str) -> dict:
    """Parse explicit Portuguese clauses, rejecting unknown or duplicate inputs."""
    import re

    keys = {"trava": "stuck_pct", "válvula": "stuck_pct", "valvula": "stuck_pct",
            "gás": "step_pct", "gas": "step_pct", "líquidos": "liquid_pct", "liquidos": "liquid_pct"}
    spec = {}
    for clause in re.split(r"[,;](?!\d)|\s+e\s+", text.strip().lower().rstrip(".")):
        match = re.fullmatch(
            r"\s*(?:trave (?:a )?)?(\w+)\s*(?:travada\s*)?(?:em|a|:|=)?\s*"
            r"\+?(\d+(?:[.,]\d+)?)\s*%\s*", clause
        )
        if not match or match[1] not in keys or keys[match[1]] in spec:
            raise ValueError("Invalid clause")
        spec[keys[match[1]]] = float(match[2].replace(",", "."))
    return {"stuck_pct": 52, "step_pct": 18, "liquid_pct": 30, **spec}


def read_request(request: dict) -> tuple[str, str]:
    from fastapi import HTTPException

    text = request.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > 1000:
        raise HTTPException(422, "Informe um cenário de até 1000 caracteres.")
    mode = request.get("mode", "local")
    if mode not in ("local", "ollama"):
        raise HTTPException(422, "Modo inválido.")
    return text, mode


def complete(prompt: str) -> str:
    from fastapi import HTTPException

    model = options()["model"]
    if not model:
        raise HTTPException(503, "Ollama não configurado.")
    try:
        from pinneapple_llm._dispatch import call_llm

        return call_llm(prompt, provider="ollama", model=model, json_mode=True,
                        temperature=0, max_tokens=160, module="studio.equipment")
    except Exception as exc:
        raise HTTPException(503, "O modelo local não respondeu.") from exc


def plan(request: dict) -> dict:
    """Convert text into bounded inputs. No model-selected code or URLs."""
    from fastapi import HTTPException

    from pinneapple_systems.digital_twin.pcv332 import from_prompt, simulate

    text, mode = read_request(request)
    try:
        if mode == "local":
            result = simulate(**_local(text))
        elif mode == "ollama":
            result = from_prompt(text, llm=complete)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, "Confira os percentuais. Exemplo: trava 52%, gás 18%, líquidos 30%.") from exc
    return {"stuck_pct": result["lock"], "step_pct": result["step"], "liquid_pct": result["liquid"]}
