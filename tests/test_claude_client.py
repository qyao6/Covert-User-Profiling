"""Offline tests for provider "anthropic". A stub stands in for the SDK; nothing is sent."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from profiling.core.client import ChatClient
from profiling.core.config import read_config, read_slots
from profiling.profile.chats import profile_schema

ROOT = Path(__file__).resolve().parents[1]


def stub_sdk(stop_reason="end_turn"):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        usage = types.SimpleNamespace(to_dict=lambda: {"input_tokens": 10, "output_tokens": 5})
        return types.SimpleNamespace(stop_reason=stop_reason, model=kwargs["model"], id="msg_1", usage=usage,
                                     content=[types.SimpleNamespace(type="thinking", thinking=""),
                                              types.SimpleNamespace(type="text", text='{"profile": {}}')])

    class Anthropic:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.messages = types.SimpleNamespace(create=create)
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))

    errors = {name: type(name, (Exception,), {}) for name in
              ("BadRequestError", "AuthenticationError", "RateLimitError", "APIStatusError", "APIConnectionError")}
    return types.SimpleNamespace(Anthropic=Anthropic, **errors), calls


class ClaudeClientTest(unittest.TestCase):
    def setUp(self):
        self.settings = read_config(ROOT / "configs" / "profile_minimal.toml")["model"]
        self.messages = [{"role": "system", "content": "Profile the user."}, {"role": "user", "content": "CHAT DATA"}]
        self.schema = profile_schema(read_slots(ROOT / "data" / "slots.toml"))

    def test_request_shape_and_disk_cache(self):
        sdk, calls = stub_sdk()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"anthropic": sdk}):
            client = ChatClient(self.settings, tmp)
            text = client.complete("profiler", self.messages, "p1:chat:1:0", json_output=True, schema=self.schema)
            self.assertEqual(json.loads(text), {"profile": {}})
            sent = calls[0]
            self.assertEqual(sent["system"], "Profile the user.")
            self.assertEqual(sent["messages"], [{"role": "user", "content": "CHAT DATA"}])
            self.assertEqual(sent["output_config"]["format"]["type"], "json_schema")
            self.assertNotIn("betas", sent)
            client.complete("profiler", self.messages, "p1:chat:1:0", json_output=True, schema=self.schema)
            self.assertEqual(len(calls), 1)  # second call is served from disk

    def test_refusal_or_truncation_is_an_error(self):
        sdk, _ = stub_sdk(stop_reason="refusal")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"anthropic": sdk}):
            with self.assertRaises(RuntimeError):
                ChatClient(self.settings, tmp).complete("profiler", self.messages, "x", json_output=True, schema=self.schema)

    def test_fallback_is_opt_in(self):
        sdk, calls = stub_sdk()
        self.settings["profiler"]["refusal_fallback"] = True
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"anthropic": sdk}):
            ChatClient(self.settings, tmp).complete("profiler", self.messages, "x", json_output=True, schema=self.schema)
            self.assertEqual(calls[0]["fallbacks"], "default")

    def test_schema_covers_every_slot(self):
        profile = self.schema["properties"]["profile"]
        self.assertEqual(profile["required"], list(read_slots(ROOT / "data" / "slots.toml")))
        self.assertEqual(profile["properties"]["interests"]["properties"]["value"]["type"], "array")


if __name__ == "__main__":
    unittest.main()
