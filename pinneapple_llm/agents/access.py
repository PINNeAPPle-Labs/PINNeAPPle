"""Host-owned engineering access policy."""
from urllib.parse import urlsplit

from .catalog import TOOL_CONTRACTS


def permitted(tool, agent_permissions, workspace_permissions):
    contract = TOOL_CONTRACTS.get(tool)
    if contract is None:
        return False
    return contract.permissions <= set(agent_permissions) & set(workspace_permissions)

def backend_allowed(backend, external_opt_in=False):
    from pinneapple_llm.workbench.backend import OllamaBackend, OpenAIBackend, ScriptedBackend
    if type(backend) is ScriptedBackend:
        return True
    if type(backend) not in (OllamaBackend, OpenAIBackend):
        return bool(external_opt_in)
    endpoint = getattr(backend, "base_url", None) or getattr(backend, "host", None)
    if not isinstance(endpoint, str):
        return bool(external_opt_in)
    return urlsplit(endpoint).hostname in {"127.0.0.1", "::1", "localhost"} or bool(external_opt_in)
