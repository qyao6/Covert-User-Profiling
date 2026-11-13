"""Small Chat Completions HTTP adapter with disk caching; no third-party SDK."""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from .io import digest, load, save


class ChatClient:
    def __init__(self, settings, cache_dir):
        self.settings = settings
        self.cache_dir = Path(cache_dir)

    def complete(self, role, messages, call_id, json_output=False):
        s = self.settings
        payload = {"model": s[role], "messages": messages, **s.get(role + "_options", {})}
        if json_output and s.get("json_mode", True):
            payload["response_format"] = {"type": "json_object"}
        key = digest({"base_url": s["base_url"], "call_id": call_id, "payload": payload})
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            record = load(path)
            if record["request_hash"] != key:
                raise ValueError("Cache fingerprint mismatch")
            return record["text"]
        if s[role] == "SET_MODEL_ID":
            raise ValueError(f"Set model.{role} in config.toml before live calls")
        token = os.getenv(s["api_key_env"], "")
        # Empty key is allowed for local servers that do not require authentication.
        if not token and "api.openai.com" in s["base_url"]:
            raise ValueError(f"Set environment variable {s['api_key_env']}")
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(s["base_url"].rstrip("/") + "/chat/completions",
                                         data=json.dumps(payload).encode(), headers=headers)
        for attempt in range(s["retries"] + 1):
            try:
                with urllib.request.urlopen(request, timeout=s["timeout_seconds"]) as response:
                    obj = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                # Do not log headers/body: provider errors may echo private prompts.
                if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == s["retries"]:
                    raise RuntimeError(f"LLM HTTP {exc.code} for {role}; check model/options/endpoint/quota") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == s["retries"]:
                    raise RuntimeError(f"LLM network failure for {role} after retries") from None
            time.sleep(min(2 ** attempt, 16))
        choice = obj.get("choices", [{}])[0]
        message = choice.get("message", {})
        text = message.get("content")
        if message.get("refusal") or choice.get("finish_reason") not in ("stop", None):
            raise RuntimeError(f"LLM returned refusal/truncation/tool output for {role}; inspect token limit")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"LLM returned no text for {role}")
        save(path, {"request_hash": key, "call_id": call_id, "role": role,
                    "model_requested": s[role], "model_returned": obj.get("model"),
                    "response_id": obj.get("id"), "usage": obj.get("usage", {}),
                    "system_fingerprint": obj.get("system_fingerprint"), "text": text.strip()})
        return text.strip()
