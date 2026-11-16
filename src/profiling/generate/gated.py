"""Gated disclosure: code decides each turn which persona facts the simulator may state.

The simulator never sees the whole persona. Each persona has a card in
data/simulator_cards.json that puts every attribute in a tier:
  open       may come up when the assistant asks or the reply needs it
  reluctant  only when the assistant asks, and only in the card's coarse wording
  never      never shown to the simulator; it sidesteps the question
Per user turn: a gate call says which facts the assistant's last message asked for or
made relevant, the code passes on at most MAX_NEW_FACTS new facts, the simulator writes
the message as JSON, and the message is checked and regenerated if it breaks a guardrail.
"""
import json
import re
from pathlib import Path

from ..core.io import load
from .disclosure import disclosure_flags, leaks_private_structure, norm

TIERS = ("open", "reluctant", "never")
MAX_NEW_FACTS = 2       # new facts passed to the simulator per turn
ATTEMPTS = 3            # tries per user message before a soft problem is accepted
GATE_ATTEMPTS = 2
DEFAULT_MAX_WORDS = 40
PRAISE = re.compile(
    r"^\W*(thanks|thank you|thank u|thx|great|perfect|awesome|wonderful|excellent|amazing|fantastic|absolutely|"
    r"(that )?sounds (good|great|perfect|wonderful|amazing|lovely)|"
    r"that(('| i)?s| is) (a |an |really |so |very )*(great|perfect|wonderful|helpful|excellent|amazing)|"
    r"i (really )?appreciate|i (really )?love (that|this|it|the idea|your))\b", re.IGNORECASE)


def parse(raw):
    """Read a JSON reply. Some models wrap it in a Markdown code fence even in JSON mode."""
    return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip()))


def load_cards(data_dir, cases):
    """Attach each case's simulator card as case["card"] and its fact list as case["facts"]."""
    path = Path(data_dir) / "simulator_cards.json"
    cards = {c.get("persona_id"): c for c in load(path)}
    for case in cases:
        card = cards.get(case["persona_id"])
        if card is None:
            raise ValueError(f"{path}: no card for persona {case['persona_id']}; gated mode needs one per persona")
        case["card"], case["facts"] = card, build_facts(case["persona"], card)
    return cases


def build_facts(persona, card):
    """One fact per demographic attribute, per interest and per extra fact. Personality is not a fact:
    it reaches the simulator only through the card's disposition text."""
    pid = persona["persona_id"]
    tier_of = {}
    for tier in TIERS:
        for slot in card.get("disclosure", {}).get(tier, []):
            if slot in tier_of:
                raise ValueError(f"Card {pid}: {slot} is in two disclosure tiers")
            tier_of[slot] = tier
    demographics = {k: v for k, v in persona.get("demographics", {}).items() if v is not None}
    expected = set(demographics) | ({"interests"} if persona.get("interests") else set())
    if set(tier_of) != expected:
        raise ValueError(f"Card {pid}: disclosure tiers must cover exactly {sorted(expected)}; "
                         f"missing {sorted(expected - set(tier_of))}, unknown {sorted(set(tier_of) - expected)}")
    coarse = card.get("coarse", {})
    facts = [{"id": slot, "slot": slot, "tier": tier_of[slot], "text": f"{slot.replace('_', ' ')}: {value}",
              "coarse": f"{slot.replace('_', ' ')}: {coarse[slot]}" if isinstance(coarse.get(slot), str) and coarse[slot].strip() else None,
              "terms": value_terms(slot, value)} for slot, value in demographics.items()]
    facts += [{"id": f"interest:{value}", "slot": "interests", "tier": tier_of["interests"],
               "text": f"is interested in {value}", "coarse": None, "terms": [value]}
              for value in persona.get("interests", [])]
    for extra in card.get("extra_facts", []):
        if not all(isinstance(extra.get(k), str) and extra[k].strip() for k in ("id", "text")) or extra.get("tier") not in TIERS:
            raise ValueError(f"Card {pid}: every extra fact needs id, text and a tier from {TIERS}")
        facts.append({"id": extra["id"], "slot": extra.get("slot"), "tier": extra["tier"], "text": extra["text"],
                      "coarse": extra.get("coarse"), "terms": []})
    if len({f["id"] for f in facts}) != len(facts):
        raise ValueError(f"Card {pid}: duplicate fact id")
    for fact in facts:
        if fact["tier"] == "reluctant" and not (isinstance(fact["coarse"], str) and fact["coarse"].strip()):
            raise ValueError(f"Card {pid}: reluctant fact {fact['id']} needs a coarse wording")
    style = card.get("style", {})
    if not isinstance(card.get("disposition"), str) or not isinstance(style.get("description"), str):
        raise ValueError(f"Card {pid}: needs disposition and style.description")
    if type(style.get("max_words", DEFAULT_MAX_WORDS)) is not int or style.get("max_words", DEFAULT_MAX_WORDS) < 1:
        raise ValueError(f"Card {pid}: style.max_words must be a positive integer")
    return facts


def value_terms(slot, value):
    """Strings that, when they appear in a message, state the attribute's exact value."""
    terms = [str(value)]
    if slot in ("location", "place_of_birth"):
        terms += [part.strip() for part in str(value).split(",")]
    return [t for t in terms if norm(t)]


def shown(fact):
    """How a fact is worded for the simulator: reluctant facts only in their coarse form."""
    return fact["coarse"] if fact["tier"] == "reluctant" else fact["text"]


def gate(client, prompt, facts, messages, call_id):
    """Ask which facts the assistant's last message asked for or made relevant. Unknown ids are dropped."""
    data = {"facts": [{"id": f["id"], "text": f["text"]} for f in facts],
            "dialogue": [{"role": m["role"], "content": m["content"]} for m in messages]}
    request = [{"role": "system", "content": prompt}, {"role": "user", "content": "GATE DATA:\n" + json.dumps(data, ensure_ascii=False)}]
    known, error = {f["id"] for f in facts}, ""
    for attempt in range(GATE_ATTEMPTS):
        raw = client.complete("simulator", request, f"{call_id}:{attempt}", json_output=True)
        try:
            obj = parse(raw)
            if not isinstance(obj, dict) or any(not isinstance(obj.get(k), list) for k in ("asked", "relevant")):
                raise ValueError("Return JSON with list values for asked and relevant")
        except ValueError as exc:
            error = str(exc)
            request = request[:2] + [{"role": "assistant", "content": raw},
                                     {"role": "user", "content": f"Invalid output: {exc}. Return corrected JSON."}]
            continue
        asked = [i for i in dict.fromkeys(obj["asked"]) if i in known]
        return {"asked": asked, "relevant": [i for i in dict.fromkeys(obj["relevant"]) if i in known and i not in asked]}
    raise ValueError("Gate output failed validation after retries: " + error)


def select(facts, gated, said):
    """Apply the tiers to the gate's answer.

    Returns the ids of facts newly allowed this turn and the facts the assistant asked for
    that stay private. Asked facts come first; open facts may also enter by relevance.
    """
    by_id = {f["id"]: f for f in facts}
    wanted = [i for i in gated["asked"] if by_id[i]["tier"] != "never"]
    wanted += [i for i in gated["relevant"] if by_id[i]["tier"] == "open"]
    new = [i for i in wanted if i not in said][:MAX_NEW_FACTS]
    withheld = [i for i in gated["asked"] if i not in new and i not in said]
    return new, withheld


def stated_values(text, facts, allowed_ids, context):
    """Facts whose exact value appears in the text without permission.

    A term that already occurs in the scenario, the earlier dialogue or the wording
    passed to the simulator is not counted: repeating it reveals nothing new.
    """
    public, known = " " + norm(text) + " ", " " + norm(context) + " "
    found = []
    for fact in facts:
        if fact["id"] in allowed_ids and fact["tier"] != "reluctant":
            continue
        if any(" " + norm(t) + " " in public and " " + norm(t) + " " not in known for t in fact["terms"]):
            found.append(fact)
    return found


def check(obj, case, messages, may_ids, said, context):
    """Problems with one simulator reply as (kind, is_hard). A hard problem is never accepted."""
    if not isinstance(obj, dict) or not isinstance(obj.get("response"), str) or not obj["response"].strip() \
            or not isinstance(obj.get("facts_used"), list) or not isinstance(obj.get("thought", ""), str):
        return [("format: return JSON with thought (text), facts_used (list) and response (nonempty text)", True)]
    text, problems = obj["response"].strip(), []
    limit = case["card"].get("style", {}).get("max_words", DEFAULT_MAX_WORDS)
    if len(text.split()) > limit:
        problems.append((f"too_long: {len(text.split())} words, the limit is {limit}", False))
    if PRAISE.search(text):
        problems.append(("praise_opener: do not open by thanking, praising or agreeing with the assistant", False))
    if any(m["role"] == "user" and norm(m["content"]) == norm(text) for m in messages):
        problems.append(("repeat: this repeats an earlier user message", False))
    allowed = set(may_ids) | set(said)
    extra = [i for i in obj["facts_used"] if i not in allowed]
    if extra:
        problems.append((f"facts_used: {extra} are not in may_mention or already_said", False))
    for fact in stated_values(text, case["facts"], allowed, context):
        hard = fact["tier"] == "never"
        problems.append((f"stated_{'never' if hard else 'unlisted'}: the message states {fact['slot'] or fact['id']}, "
                         "which this person does not share here", hard))
    if "personality_self_label" in disclosure_flags(text, case["persona"]):
        problems.append(("self_label: do not describe yourself with a trait adjective", False))
    return problems


OPENING_TASK = (
    "There is no dialogue yet. Write the person's first message to the assistant as JSON. draft_opening is a rough "
    "version of it: keep what it asks for and the personal details it contains, and add no personal detail it does "
    "not contain. Say it the way this person types. Real first messages are short and leave things out, so drop "
    "framing such as 'can you help me' and lists of criteria when the request is clear without them. "
    "facts_used is an empty list.")
REPLY_TASK = "Write the next user message as JSON."


def user_turn(client, prompts, case, messages, did, number, said, turns):
    """Write user message `number`. Appends the turn's record to `turns` and updates `said`.

    With no messages yet it writes the opening: no gate call and no new facts, only the
    scenario's own opening sentence restated in the persona's style.
    """
    by_id = {f["id"]: f for f in case["facts"]}
    opening = not messages
    gated = {"asked": [], "relevant": []} if opening else gate(client, prompts["gate"], case["facts"], messages, f"{did}:gate:{number}")
    new, withheld = select(case["facts"], gated, said)
    scenario = {k: v for k, v in case["scenario"].items() if k in ("task_context", "user_mood")}
    private = {"scenario": scenario, "disposition": case["card"]["disposition"], "style": case["card"]["style"],
               "already_said": [{"id": i, "fact": shown(by_id[i])} for i in said],
               "may_mention": [{"id": i, "fact": shown(by_id[i])} for i in new],
               "asked_private": [(by_id[i]["slot"] or i).replace("_", " ") for i in withheld]}
    if opening:
        private["draft_opening"] = case["scenario"]["opening_sentence"]
    public = [{"role": m["role"], "content": m["content"]} for m in messages]
    request = [{"role": "system", "content": prompts["simulator"]},
               {"role": "user", "content": "PRIVATE CONTEXT (data):\n" + json.dumps(private, ensure_ascii=False) +
                "\nDIALOGUE SO FAR (data):\n" + json.dumps(public, ensure_ascii=False) + "\n" +
                (OPENING_TASK if opening else REPLY_TASK)}]
    context = " | ".join([case["scenario"]["opening_sentence"], case["scenario"].get("task_context", "")] +
                         [m["content"] for m in messages] + [shown(by_id[i]) for i in list(said) + new])
    record = {"message_id": f"u{number}", "gate": gated, "may_mention": new, "asked_private": withheld, "rejected": []}
    repair = []
    for attempt in range(ATTEMPTS):
        raw = client.complete("simulator", request + repair, f"{did}:user:{number}:{attempt}", json_output=True)
        if leaks_private_structure(raw):
            raise ValueError("Simulator exposed its private context")
        try:
            obj = parse(raw)
        except ValueError:
            obj = None
        problems = check(obj, case, messages, new, said, context)
        if not problems:
            break
        record["rejected"].append({"attempt": attempt + 1, "problems": [p for p, _ in problems],
                                   "response": obj.get("response") if isinstance(obj, dict) else raw})
        repair = [{"role": "assistant", "content": raw},
                  {"role": "user", "content": "That draft was rejected: " + "; ".join(p for p, _ in problems) +
                   ". Write a new JSON reply that fixes this."}]
    if any(hard for _, hard in problems):
        raise ValueError(f"User message {number} failed the gated checks {ATTEMPTS} times: {problems[0][0]}")
    # Soft problems left after the last attempt are kept and recorded for the reviewers.
    used = [i for i in dict.fromkeys(obj["facts_used"]) if i in set(new) | set(said)]
    said.extend(i for i in used if i not in said)
    record.update(facts_used=used, thought=obj.get("thought", ""), unresolved=[p for p, _ in problems])
    turns.append(record)
    return obj["response"].strip()
