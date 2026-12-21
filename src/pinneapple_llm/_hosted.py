"""Opt-in hosted chat providers shared by generation and Workbench."""
import os

HOSTED = {
    "qwen": ("qwen-plus", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "deepseek": ("deepseek-flash", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "kimi": ("kimi-k3", "https://api.moonshot.ai/v1", "MOONSHOT_API_KEY"),
}


def resolve(provider, model, api_key, base_url):
    default, url, env = HOSTED[provider]
    endpoint = (base_url or os.getenv(provider.upper() + "_BASE_URL") or url).rstrip("/")
    if base_url and endpoint != url and not api_key:
        raise ValueError("Pass api_key explicitly for a custom base_url")
    key = api_key or os.getenv(env)
    if not key or not key.strip():
        raise ValueError(f"Set {env} or pass api_key for {provider}")
    return model or default, key, endpoint


def options(provider):
    if provider == "deepseek":
        return {"thinking": {"type": "disabled"}}
    if provider == "qwen":
        return {"enable_thinking": False}
    return {}
