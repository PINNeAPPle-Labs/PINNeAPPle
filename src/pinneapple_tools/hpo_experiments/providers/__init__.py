from .gemini_provider import GeminiProvider, GeminiProviderConfig

__all__ = ["GeminiProvider", "GeminiProviderConfig", "as_provider"]


def as_provider(provider):
    """Whatever the caller has, in the shape the agents call: ``generate(prompt=, ...)``.

    ``GeminiProvider`` keeps working -- it is the provider this package shipped
    with and the one the existing verifiers expect. Anything else gets one chance
    through the shared layer: a ``pinneapple_llm.LLMAssist`` is adapted with
    ``to_hpo_provider()``, so a local Ollama or any other configured provider runs
    the same agents (#550). An object that already speaks ``generate`` passes
    through untouched.
    """
    if provider is None:
        return None
    if hasattr(provider, "generate"):
        return provider
    to_provider = getattr(provider, "to_hpo_provider", None)
    if to_provider is not None:
        return to_provider()
    raise TypeError("provider must speak generate(prompt=, ...) or be a pinneapple_llm.LLMAssist")
