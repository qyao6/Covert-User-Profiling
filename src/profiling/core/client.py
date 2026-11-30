"""Model client with disk caching.

provider "openai": a small Chat Completions HTTP adapter, standard library only.
provider "anthropic": Claude through the official SDK (pip install -e ".[claude]").
"""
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
        self.claude = {}  # one SDK client per role, created on first use

    def complete(self, role, messages, call_id, json_output=False, schema=None):
        """Return the reply text. `schema` is a JSON Schema for the reply; providers that can enforce it do."""
        s, r = self.settings, self.settings[role]  # r: this role's model and endpoint
        if r["provider"] == "anthropic":
            return self.complete_claude(role, messages, call_id, schema if json_output else None)
        payload = {"model": r["model"], "messages": messages, **r["options"]}
        if json_output and r["json_mode"]:
            payload["response_format"] = {"type": "json_object"}
        key = digest({"base_url": r["base_url"], "call_id": call_id, "payload": payload})
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            record = load(path)
            if record["request_hash"] != key:
                raise ValueError("Cache fingerprint mismatch")
            return record["text"]
        if r["model"] == "SET_MODEL_ID":
            raise ValueError(f"Set model.{role} in the config before live calls")
        token = os.getenv(r["api_key_env"], "")
        # Empty key is allowed for local servers that do not require authentication.
        if not token and "api.openai.com" in r["base_url"]:
            raise ValueError(f"Set {r['api_key_env']} in .env (see .env_template) or in your shell")
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(r["base_url"].rstrip("/") + "/chat/completions",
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
                    "model_requested": r["model"], "base_url": r["base_url"], "model_returned": obj.get("model"),
                    "response_id": obj.get("id"), "usage": obj.get("usage", {}),
                    "system_fingerprint": obj.get("system_fingerprint"), "text": text.strip()})
        return text.strip()

    def claude_client(self, role):
        if role not in self.claude:
            try:
                import anthropic
            except ImportError:
                raise ValueError('provider "anthropic" needs the Anthropic SDK: pip install -e ".[claude]"') from None
            s, r = self.settings, self.settings[role]
            kwargs = {"timeout": s["timeout_seconds"], "max_retries": s["retries"]}
            if os.getenv(r["api_key_env"]):  # otherwise the SDK resolves its own credentials
                kwargs["api_key"] = os.environ[r["api_key_env"]]
            if r["base_url"]:
                kwargs["base_url"] = r["base_url"]
            self.claude[role] = anthropic.Anthropic(**kwargs)
        return self.claude[role]

    def complete_claude(self, role, messages, call_id, schema=None):
        r = self.settings[role]
        options = dict(r["options"])
        payload = {"model": r["model"], "max_tokens": options.pop("max_tokens", 16000),
                   "messages": [m for m in messages if m["role"] != "system"], **options}
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        if system:
            payload["system"] = system
        if schema is not None and r["json_mode"]:  # structured output: the reply is valid JSON of this shape
            payload["output_config"] = {**payload.get("output_config", {}), "format": {"type": "json_schema", "schema": schema}}
        key = digest({"provider": "anthropic", "base_url": r["base_url"], "call_id": call_id, "payload": payload,
                      "refusal_fallback": r["refusal_fallback"]})
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            record = load(path)
            if record["request_hash"] != key:
                raise ValueError("Cache fingerprint mismatch")
            return record["text"]
        if r["model"] == "SET_MODEL_ID":
            raise ValueError(f"Set model.{role} in the config before live calls")
        client = self.claude_client(role)
        import anthropic
        try:
            if r["refusal_fallback"]:  # on a safety decline the API reruns the request on a fallback model
                response = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **payload)
            else:
                response = client.messages.create(**payload)
        except anthropic.BadRequestError as exc:
            raise RuntimeError(f"Claude rejected the request for {role}: {exc.message}") from None
        except anthropic.AuthenticationError:
            raise RuntimeError(f"Claude authentication failed for {role}; set {r['api_key_env']} in .env") from None
        except anthropic.RateLimitError:
            raise RuntimeError(f"Claude rate limit for {role} after retries") from None
        except anthropic.APIStatusError as exc:
            raise RuntimeError(f"Claude HTTP {exc.status_code} for {role}; check model/options/quota") from None
        except anthropic.APIConnectionError:
            raise RuntimeError(f"Claude network failure for {role} after retries") from None
        if response.stop_reason != "end_turn":  # refusal, max_tokens, ...
            raise RuntimeError(f"Claude stopped with {response.stop_reason} for {role}")
        text = next((b.text for b in response.content if b.type == "text"), "")
        if not text.strip():
            raise RuntimeError(f"Claude returned no text for {role}")
        save(path, {"request_hash": key, "call_id": call_id, "role": role, "model_requested": r["model"],
                    "base_url": r["base_url"], "model_returned": response.model, "response_id": response.id,
                    "usage": response.usage.to_dict(), "text": text.strip()})
        return text.strip()
