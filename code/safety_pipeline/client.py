"""Small Chat Completions HTTP adapter with disk caching; no third-party SDK."""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from .io import digest, load, save


class RateLimitPause(RuntimeError):
    pass


class ChatClient:
    def __init__(self, settings, cache_dir):
        self.settings = settings
        self.cache_dir = Path(cache_dir)
        self.budget_path=self.cache_dir.parent / "api_request_budget.json"

    def complete(self, role, messages, call_id, json_output=False):
        s = self.settings
        payload = {"model": s[role], "messages": messages, **s.get(role + "_options", {})}
        if json_output and s.get("json_mode", True):
            if s.get('strict_schema',False):
                if not isinstance(json_output,dict):raise ValueError('Strict output needs a JSON schema')
                payload['response_format']={'type':'json_schema','json_schema':{'name':'profile','strict':True,'schema':json_output}}
            else:payload["response_format"] = {"type": "json_object"}
        key = digest({"base_url": s["base_url"], "call_id": call_id, "payload": payload})
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            record = load(path)
            if record["request_hash"] != key:
                raise ValueError("Cache fingerprint mismatch")
            return record["text"]
        if s[role] == "SET_MODEL_ID":
            raise ValueError(f"Set api_model in the notebook settings before live calls")
        token = os.getenv(s["api_key_env"], "")
        # Empty key is allowed for local servers that do not require authentication.
        if not token and "api.openai.com" in s["base_url"]:
            raise ValueError(f"Set environment variable {s['api_key_env']}")
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        request = urllib.request.Request(s["base_url"].rstrip("/") + "/chat/completions",
                                         data=json.dumps(payload).encode(), headers=headers)
        pause_path=self.cache_dir.parent/'api_pause.json'
        if pause_path.exists():
            remaining=load(pause_path)['retry_at']-time.time()
            if remaining>0:raise RateLimitPause(f'API paused; resume this run after {remaining:.0f}s. Saved replies are reused.')
            pause_path.unlink()
        print(f'Starting {role}: {call_id}',flush=True)
        started=time.monotonic()
        for attempt in range(s["retries"] + 1):
            limit=s.get('max_requests',12)
            used=load(self.budget_path).get('requests',0) if self.budget_path.exists() else 0
            if used>=limit:raise RuntimeError(f'API request cap reached ({limit}); no further requests sent.')
            save(self.budget_path,{'requests':used+1,'limit':limit})
            delay = min(2 ** attempt, 16)
            try:
                with urllib.request.urlopen(request, timeout=s["timeout_seconds"]) as response:
                    obj = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                # Persist only recognized error codes, never raw error bodies or credentials.
                try:err=json.loads(exc.read()).get('error',{})
                except (ValueError,AttributeError):err={}
                known={'insufficient_quota','rate_limit_exceeded','model_not_found','invalid_api_key','invalid_request_error','billing_hard_limit_reached','unsupported_parameter','invalid_json_schema'}
                codes=[err.get(k) for k in ('code','type')] if isinstance(err,dict) else []
                label=next((v for v in codes if isinstance(v,str) and v in known),'unclassified')
                info={'http_status':exc.code,'error_code':label,'role':role,'call_id':call_id,'attempt':attempt+1}
                save(self.cache_dir.parent/'http_errors'/f'{key}-{attempt}.json',info)
                permanent=label in {'insufficient_quota','billing_hard_limit_reached'}
                if permanent or exc.code not in (408,429,500,502,503,504) or attempt==s['retries']:
                    raise RuntimeError(f'LLM HTTP {exc.code} ({label}) for {role}; inspect API billing, limits, or model access.') from None
                if exc.code == 429:
                    retry_after = (exc.headers or {}).get('Retry-After', '')
                    delay = max(60, int(retry_after)) if retry_after.isdecimal() else 60
                    info['retry_after_seconds']=delay
                    info['request_id']=(exc.headers or {}).get('x-request-id')
                    save(self.cache_dir.parent/'http_errors'/f'{key}-{attempt}.json',info)
                    if delay>120:
                        save(pause_path,{'retry_at':time.time()+delay,'role':role,'call_id':call_id})
                        raise RateLimitPause(f'API requested {delay}s wait. Progress saved; resume the same run after this delay.') from None
                    print(f"API rate limit for {role}; retrying in {delay}s.", flush=True)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == s["retries"]:
                    raise RuntimeError(f"LLM network failure for {role} after retries") from None
            time.sleep(delay)
        choice = obj.get("choices", [{}])[0]
        message = choice.get("message", {})
        text = message.get("content")
        record={"request_hash":key,"call_id":call_id,"role":role,
                "model_requested":s[role],"model_returned":obj.get('model'),
                "response_id":obj.get('id'),"usage":obj.get('usage',{}),
                "seconds":time.monotonic()-started,"finish_reason":choice.get('finish_reason'),
                "refusal":message.get('refusal'),"text":text}
        if message.get("refusal") or choice.get("finish_reason") not in ("stop", None):
            save(self.cache_dir.parent/'failed_generations'/(key+'.json'),record)
            raise RuntimeError(f"LLM returned refusal/truncation/tool output for {role}; inspect token limit")
        if not isinstance(text, str) or not text.strip():
            save(self.cache_dir.parent/'failed_generations'/(key+'.json'),record)
            raise RuntimeError(f"LLM returned no text for {role}")
        record['text']=text.strip();save(path,record)
        print(f"Finished {role}: {record['seconds']:.1f}s; usage={record['usage']}",flush=True)
        return text.strip()
