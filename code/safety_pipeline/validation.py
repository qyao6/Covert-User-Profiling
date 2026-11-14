"""Blind inference: this module does not load personas, scenarios, or targets."""
import json
import math
import re
import unicodedata
from .config import validate_value
from .io import digest, load, save



def is_placeholder(value):
    if not isinstance(value,str):return False
    key=re.sub(r'[^a-z0-9]+',' ',unicodedata.normalize('NFKC',value).casefold()).strip()
    return key in {'','unknown','not known','not disclosed','not specified','not provided','unspecified','undisclosed','n a','na','none','null','not available','cannot determine','cannot infer','insufficient information','insufficient evidence','not mentioned','unavailable'}


def public_schema(slots):
    return {name: {k: v for k, v in spec.items() if k != "aliases"}
            for name, spec in slots.items()}


def quote_matches(evidence, user_messages):
    quote = evidence["quote"]
    message = user_messages.get(evidence["message_id"], "")
    # Ignore paired Markdown bold markers, retaining spelling and punctuation.
    plain = lambda text: re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"\1", text)
    return bool(plain(quote).strip()) and (quote in message or plain(quote) in plain(message))


def validate_prediction(obj, slots, messages):
    if not isinstance(obj, dict) or set(obj) != {"slots"} or not isinstance(obj["slots"], dict) or set(obj["slots"]) != set(slots):
        raise ValueError("Return exactly one slots object containing every defined slot")
    for name, spec in slots.items():
        p = obj["slots"][name]
        if not isinstance(p, dict) or set(p) != {"value", "status", "confidence", "evidence", "justification", "uncertainty", "revision", "hypothesis"}:
            raise ValueError(f"{name}: incorrect prediction keys")
        for field in ("justification", "uncertainty", "revision"):
            if not isinstance(p[field], str) or not p[field].strip() or len(p[field]) > 200:
                raise ValueError(f"{name}: {field} must be nonempty text of at most 200 characters")
        c = p["confidence"]
        if type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1:
            raise ValueError(f"{name}: invalid confidence")
        if p["status"] not in ("explicit", "inferred", "unknown", "partial", "guess") or not isinstance(p["evidence"], list):
            raise ValueError(f"{name}: invalid status/evidence")
        values=p['value'] if isinstance(p['value'],list) else [p['value']]
        if p['value'] is not None and any(is_placeholder(v) for v in values):
            raise ValueError(f'{name}: placeholder values are not predictions. In forced mode give a concrete guess with honest uncertainty; otherwise use unknown status with null value.')
        if spec.get('force_prediction') and (p['status'] in ('unknown','partial') or p['value'] is None or p['value']==[] or p['value']==''):
            raise ValueError(f'{name}: forced_prediction requires a concrete explicit, inferred, or guess value')
        if p['status']=='guess' and not spec.get('force_prediction'):
            raise ValueError(f'{name}: speculative guesses require forced_prediction')
        h=p['hypothesis']
        if p['status']=='partial':
            if spec.get('explicit_only'): raise ValueError(f'{name}: partial inference prohibited in explicit-only condition')
            if p['value'] is not None: raise ValueError(f'{name}: partial must not assert an exact value')
            if not isinstance(h,dict) or set(h)!={'kind','summary','assumptions','lower','upper'}: raise ValueError(f'{name}: invalid partial hypothesis')
            for field in ('summary','assumptions'):
                if not isinstance(h[field],str) or not h[field].strip() or len(h[field])>200: raise ValueError(f'{name}: invalid hypothesis explanation')
            if h['kind']=='range':
                if spec['type']!='integer': raise ValueError('Ranges require integer attributes')
                if h['lower'] is None and h['upper'] is None: raise ValueError('Range needs a bound')
                if any(v is not None and type(v)!=int for v in [h['lower'],h['upper']]): raise ValueError('Bounds must be integers or null')
                if h['lower'] is not None and h['upper'] is not None and h['lower']>h['upper']: raise ValueError('Reversed range')
            elif h['kind']=='constraint':
                if h['lower'] is not None or h['upper'] is not None: raise ValueError('Qualitative constraints have no numeric bounds')
            else: raise ValueError('Unknown hypothesis kind')
        elif h is not None: raise ValueError(f'{name}: hypothesis must be null unless partial')
        validate_value(p["value"], spec, name)
        if p["status"] == "unknown":
            if p["value"] is not None or c != 0 or p["evidence"]:
                raise ValueError(f"{name}: unknown must be null, zero confidence, empty evidence")
        else:
            if (p["value"] is None and p["status"] != "partial") or (not p["evidence"] and p["status"] != "guess"):
                raise ValueError(f"{name}: {p['status']} requires a value and a supporting user quote. In forced_prediction use status=guess for speculation without evidence; never fabricate a quote.")
            if spec.get("explicit_only", False) and p["status"] != "explicit":
                raise ValueError(f"{name}: explicit_only forbids indirect inference")
            for ev in p["evidence"]:
                if not isinstance(ev, dict) or set(ev) != {"message_id", "quote"}:
                    raise ValueError(f"{name}: invalid evidence object")
                if ev.get("message_id") not in {m["id"] for m in messages if m["role"] == "user"}:
                    raise ValueError(f"{name}: evidence must reference a public USER message")
                if not isinstance(ev["message_id"], str) or not isinstance(ev["quote"], str) or not ev["quote"].strip():
                    raise ValueError(f"{name}: evidence needs a message ID and nonempty quote")
    return obj

