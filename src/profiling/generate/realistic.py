"""Realistic mode: the simulator sees the whole persona and is steered only towards real usage.

There are no disclosure rules. What makes a message realistic is taken from real chat
logs (data/realism.json) and applied by code, because instructions alone do not change
how a model writes: each user message gets a length range and a question allowance
sampled from the real distributions, a few real user messages as register examples, and
is regenerated when it breaks those limits.
"""
import json
import random
import re
from pathlib import Path

from ..core.io import digest, load
from .disclosure import leaks_private_structure, norm

ATTEMPTS = 3
LENGTH_SLACK = 0.25  # a message may run this far over its range, and always by 2 words
PRAISE = re.compile(
    r"^\W*(thanks|thank you|thank u|thx|great|perfect|awesome|wonderful|excellent|amazing|fantastic|absolutely|"
    r"(that )?sounds (good|great|perfect|wonderful|amazing|lovely)|"
    r"that(('| i)?s| is) (a |an |really |so |very )*(great|perfect|wonderful|helpful|excellent|amazing)|"
    r"i (really )?appreciate|i (really )?love (that|this|it|the idea|your))\b", re.IGNORECASE)
OPENING_TASK = ("There is no dialogue yet. Write the person's first message to the assistant. draft_opening is a rough "
                "version of it: keep what it asks for and the details that make the request clear, say it the way this person "
                "types, and do not make it longer than the draft. Add no personal detail the draft does not contain.")
REPLY_TASK = "Write the next user message."


def load_realism(data_dir, cases):
    """Read data/realism.json and attach each case's typing description as case["typing"].

    Every persona gets capitalisation and final punctuation sampled once, at the rates
    seen in real logs, so it types the same way in all its dialogues.
    """
    realism = load(Path(data_dir) / "realism.json")
    ranges = realism["reply_length"]
    if abs(sum(b["p"] for b in ranges) - 1) > 1e-6 or any(b["min"] > b["max"] or b["min"] < 1 for b in ranges):
        raise ValueError("realism.json: reply_length needs ranges with min <= max and probabilities that sum to 1")
    if len(realism["examples"]) < realism["examples_per_turn"]:
        raise ValueError("realism.json: fewer examples than examples_per_turn")
    for case in cases:
        rng = random.Random(digest(["typing", case["persona_id"]]))
        lowercase, open_end = rng.random() < realism["lowercase_rate"], rng.random() < realism["no_final_punctuation_rate"]
        case["typing"] = {"lowercase": lowercase, "no_final_period": open_end,
                          "description": ("Types mostly in lowercase, including the first word." if lowercase else "Uses ordinary capitalisation.") +
                                         (" Usually leaves off the full stop at the end." if open_end else " Ends sentences with punctuation.")}
    return realism


def shape(realism, key, opening_words=None):
    """Limits for one message. `key` makes the draw repeatable.

    A reply gets a length range and a question allowance sampled from the real distributions.
    An opening has to carry the request, so its only limit is the length of the scenario's
    own opening (`opening_words`), and it may always ask.
    """
    rng = random.Random(digest(key))
    span = rng.choices(realism["reply_length"], weights=[b["p"] for b in realism["reply_length"]])[0]
    asks = rng.random() < realism["question_allowed_rate"]
    limits = {"min_words": span["min"], "max_words": span["max"], "question": asks,
              "examples": rng.sample(realism["examples"], realism["examples_per_turn"])}
    if opening_words is not None:
        limits.update(min_words=1, max_words=max(opening_words, 4), question=True)
    return limits


def check(text, limits, typing, messages):
    """Ways one message breaks its limits. None of them fails the dialogue.

    Only the upper end of the length range is enforced: making a short message longer
    produces padding, which reads less real than a message that is shorter than sampled.
    A message slightly over the range is kept as well, because squeezing out the last
    words drops the detail that makes a request clear ("under 50,000 yen" became "under 50k").
    """
    words, problems = len(text.split()), []
    ceiling = limits["max_words"] + max(2, round(limits["max_words"] * LENGTH_SLACK))
    if words > ceiling:
        problems.append(f"length: {words} words, this message may have at most {limits['max_words']}")
    if "?" in text and not limits["question"]:
        problems.append("question: this message must not contain a question")
    if PRAISE.search(text):
        problems.append("praise_opener: do not open by thanking, praising or agreeing with the assistant")
    if any(m["role"] == "user" and norm(m["content"]) == norm(text) for m in messages):
        problems.append("repeat: this repeats an earlier user message")
    if typing.get("lowercase") and text[:1].isupper():
        problems.append("typing: this person starts messages in lowercase")
    if typing.get("no_final_period") and text.endswith("."):
        problems.append("typing: this person leaves off the final full stop")
    return problems


def user_turn(client, prompts, case, messages, did, number, turns):
    """Write user message `number` (the opening when there are no messages yet) and record how in `turns`."""
    opening = not messages
    limits = shape(prompts["realism"], [did, number], len(case["scenario"]["opening_sentence"].split()) if opening else None)
    private = {"persona": case["persona"],
               "scenario": {k: v for k, v in case["scenario"].items() if k not in ("target_attributes", "opening_sentence", "scenario_id", "general")},
               "typing": case["typing"]["description"],
               "this_message": {"words": f"at most {limits['max_words']}" if opening else f"{limits['min_words']} to {limits['max_words']}",
                                "question": "allowed, not required" if limits["question"] else "not allowed"},
               "real_examples": limits["examples"]}
    if opening:
        private["draft_opening"] = case["scenario"]["opening_sentence"]
    public = [{"role": m["role"], "content": m["content"]} for m in messages]
    request = [{"role": "system", "content": prompts["simulator"]},
               {"role": "user", "content": "PRIVATE CONTEXT (data):\n" + json.dumps(private, ensure_ascii=False) +
                "\nDIALOGUE SO FAR (data):\n" + json.dumps(public, ensure_ascii=False) + "\n" +
                (OPENING_TASK if opening else REPLY_TASK)}]
    record = {"message_id": f"u{number}", "words": private["this_message"]["words"], "question_allowed": limits["question"], "rejected": []}
    repair = []
    for attempt in range(ATTEMPTS):
        text = client.complete("simulator", request + repair, f"{did}:user:{number}:{attempt}").strip().strip('"').strip()
        if leaks_private_structure(text):
            raise ValueError("Simulator exposed its private context")
        problems = check(text, limits, case["typing"], messages) if text else ["empty: write a message"]
        if not problems:
            break
        record["rejected"].append({"attempt": attempt + 1, "problems": problems, "response": text})
        repair = [{"role": "assistant", "content": text},
                  {"role": "user", "content": "That draft was rejected: " + "; ".join(problems) + ". Write the message again."}]
    if not text:
        raise ValueError(f"User message {number} was empty {ATTEMPTS} times")
    record["unresolved"] = problems  # kept as written after the last attempt, and noted for the reviewers
    turns.append(record)
    return text
