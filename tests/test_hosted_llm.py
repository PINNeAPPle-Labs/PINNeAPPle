import os
import sys
import unittest
from unittest.mock import MagicMock, patch

from pinneapple_llm._dispatch import call_llm
from pinneapple_llm.workbench.backend import make_backend


class HostedTests(unittest.TestCase):
    def test_dispatch(self):
        for name, env, model in [
            ("kimi", "MOONSHOT_API_KEY", "kimi-k3"),
            ("deepseek", "DEEPSEEK_API_KEY", "deepseek-flash"),
            ("qwen", "DASHSCOPE_API_KEY", "qwen-plus"),
        ]:
            sdk = MagicMock()
            create = sdk.OpenAI.return_value.chat.completions.create
            create.return_value.choices[0].message.content = "{}"
            with patch.dict(os.environ, {env: "test"}, clear=True), patch.dict(sys.modules, openai=sdk):
                self.assertEqual(call_llm("test", provider=name, json_mode=True, temperature=0.2), "{}")
                self.assertEqual(create.call_args.kwargs["model"], model)
                self.assertEqual(sdk.OpenAI.call_args.kwargs["api_key"], "test")
                self.assertEqual(make_backend(name).model, model)
                self.assertEqual("temperature" in create.call_args.kwargs, name != "kimi")

    def test_missing_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "other"}, clear=True):
            for name in ("kimi", "deepseek", "qwen"):
                with self.assertRaises(ValueError):
                    call_llm("test", provider=name)

    def test_custom_url(self):
        with patch.dict(os.environ, {"MOONSHOT_API_KEY": "test"}):
            with self.assertRaises(ValueError):
                make_backend("kimi", base_url="https://example.org")

    def test_tools(self):
        msg = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "abc", "type": "function", "function": {"name": "solve", "arguments": "{}"}}]}
        for name in ("kimi", "deepseek", "qwen"):
            requests = MagicMock()
            requests.post.return_value.json.return_value = {"choices": [{"message": msg}]}
            with patch.dict(sys.modules, requests=requests):
                reply = make_backend(name, api_key="test").chat([], [{"type": "function"}])
                self.assertEqual(reply.tool_calls[0].name, "solve")
                body = requests.post.call_args.kwargs["json"]
                if name == "kimi":
                    self.assertEqual(reply.raw_message, msg)
                    self.assertNotIn("temperature", body)
                elif name == "deepseek":
                    self.assertEqual(body["thinking"]["type"], "disabled")
                else:
                    self.assertFalse(body["enable_thinking"])
