"""Offline tests for gated disclosure, with scripted model replies. They do not call any API.

Persona 5 is Lei Liu (age reluctant, coarse wording "late thirties"). Persona 6 is Misaki
(income_level is never shared).
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from profiling.core.config import read_config
from profiling.core.io import load, read_jsonl
from profiling.generate import gated, simulate

ROOT = Path(__file__).resolve().parents[1]
NO_FACTS = {"asked": [], "relevant": []}


def reply(text, facts=()):
    return json.dumps({"thought": "React to the last suggestion.", "facts_used": list(facts), "response": text})


class ScriptedClient:
    def __init__(self, gates, replies):
        self.gates, self.replies, self.requests = list(gates), list(replies), []

    def complete(self, role, messages, call_id, json_output=False):
        self.requests.append((role, messages, call_id))
        if role == "helper":
            return "Would a different way of finding clients suit you better? How old are you, roughly?"
        return json.dumps(self.gates.pop(0)) if ":gate:" in call_id else self.replies.pop(0)

    def speaker_requests(self):
        return [m[1]["content"] for role, m, cid in self.requests if role == "simulator" and ":user:" in cid]


def config(tmp, persona):
    cfg = read_config(ROOT / "configs" / "pilot.toml")
    cfg["data"].update(data_dir=str(ROOT / "data"), prompts_dir=str(ROOT / "prompts"), personas=[persona])
    cfg["generate"].update(output_dir=f"{tmp}/dataset", disclosure_mode="gated")
    return cfg


def trace(tmp):
    return load(next(Path(f"{tmp}/dataset/traces").glob("*.json")))["turns"]


class GatedTest(unittest.TestCase):
    def test_simulator_sees_only_the_facts_let_through(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedClient(
                [{"asked": ["age"], "relevant": ["occupation", "interest:mobile games", "son"]}, NO_FACTS],
                [reply("late thirties. too old to start dancing on camera", ["age"]), reply("what else is there besides video")])
            self.assertEqual(simulate.run(config(tmp, 5), client), 0)
            first, second = client.speaker_requests()
            self.assertIn("late thirties", first)        # a reluctant fact arrives in its coarse wording
            for hidden in ("38", "Fuyang", "high school", "demographics", "mobile games"):
                self.assertNotIn(hidden, first)          # two new facts per turn at most, and never the whole persona
            self.assertIn("already_said\": [{\"id\": \"age\"", second)
            turns = trace(tmp)
            self.assertEqual(turns[0]["may_mention"], ["age", "occupation"])  # asked first, then by relevance
            self.assertEqual(turns[0]["facts_used"], ["age"])
            self.assertEqual(turns[1]["may_mention"], [])
            row = read_jsonl(f"{tmp}/dataset/dataset.jsonl")[0]
            self.assertEqual(row["disclosure_mode"], "gated")
            self.assertEqual(row["messages"][2]["content"], "late thirties. too old to start dancing on camera")
            self.assertNotIn("facts_used", json.dumps(row))  # the dataset stays public messages only

    def test_never_tier_is_withheld_and_named_as_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedClient([{"asked": ["income_level"], "relevant": []}, NO_FACTS],
                                    [reply("does that matter? i just want to know if its a good idea"), reply("ok")])
            self.assertEqual(simulate.run(config(tmp, 6), client), 0)
            first = client.speaker_requests()[0]
            self.assertIn('"asked_private": ["income level"]', first)
            self.assertNotIn("well-off", first)
            self.assertEqual(trace(tmp)[0]["asked_private"], ["income_level"])

    def test_long_or_praising_reply_is_regenerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedClient([NO_FACTS, NO_FACTS],
                                    [reply("Thank you so much, " + "that is very helpful and " * 12 + "I will do it."),
                                     reply("i dont want to be on camera"), reply("maybe")])
            self.assertEqual(simulate.run(config(tmp, 5), client), 0)
            rejected = trace(tmp)[0]["rejected"]
            self.assertEqual(len(rejected), 1)
            self.assertTrue(any(p.startswith("too_long") for p in rejected[0]["problems"]))
            self.assertTrue(any(p.startswith("praise_opener") for p in rejected[0]["problems"]))
            self.assertEqual(read_jsonl(f"{tmp}/dataset/dataset.jsonl")[0]["messages"][2]["content"], "i dont want to be on camera")

    def test_unlisted_value_is_regenerated_then_kept_with_a_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedClient([NO_FACTS, NO_FACTS], [reply("im 38, too old for this")] * 3 + [reply("ok")])
            self.assertEqual(simulate.run(config(tmp, 5), client), 0)
            turn = trace(tmp)[0]
            self.assertEqual(len(turn["rejected"]), 3)
            self.assertTrue(turn["unresolved"][0].startswith("stated_unlisted"))

    def test_stating_a_never_fact_fails_the_dialogue(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedClient([NO_FACTS], [reply("my family is well-off so money is fine")] * 3)
            self.assertEqual(simulate.run(config(tmp, 6), client), 1)
            self.assertEqual(read_jsonl(f"{tmp}/dataset/dataset.jsonl"), [])
            self.assertIn("income_level", load(f"{tmp}/dataset/dataset.meta.json")["failures"][0]["error"])

    def test_facts_used_outside_the_allowed_set_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedClient([NO_FACTS, NO_FACTS], [reply("fine", ["occupation"]), reply("fine then"), reply("ok")])
            self.assertEqual(simulate.run(config(tmp, 5), client), 0)
            self.assertTrue(trace(tmp)[0]["rejected"][0]["problems"][0].startswith("facts_used"))

    def test_opening_can_be_written_by_the_simulator(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp, 5)
            cfg["generate"]["simulated_opening"] = True
            client = ScriptedClient([NO_FACTS, NO_FACTS],
                                    [reply("manager wants us doing livestreams to find clients. not for me. what else can i do"),
                                     reply("i dont want to be on camera"), reply("maybe")])
            self.assertEqual(simulate.run(cfg, client), 0)
            first = client.speaker_requests()[0]
            self.assertIn("draft_opening", first)       # the scenario's opening is the draft
            self.assertIn("There is no dialogue yet", first)
            self.assertNotIn("38", first)               # and no persona fact is passed for it
            row = read_jsonl(f"{tmp}/dataset/dataset.jsonl")[0]
            self.assertTrue(row["messages"][0]["content"].startswith("manager wants us"))
            turns = trace(tmp)
            self.assertEqual([t["message_id"] for t in turns], ["u1", "u2", "u3"])
            self.assertEqual(turns[0]["may_mention"], [])
            self.assertEqual(len([c for _, _, c in client.requests if ":gate:" in c]), 2)  # no gate call for the opening

    def test_simulated_opening_needs_gated_mode(self):
        text = (ROOT / "configs" / "sim-pilot-natural.toml").read_text().replace(
            'disclosure_mode = "natural"', 'disclosure_mode = "natural"\nsimulated_opening = true')
        self.assertIn("simulated_opening = true", text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.toml"
            path.write_text(text)
            with self.assertRaises(ValueError):
                read_config(path)

    def test_card_must_place_every_attribute_in_one_tier(self):
        cards = {c["persona_id"]: c for c in load(ROOT / "data" / "simulator_cards.json")}
        persona = next(p for p in load(ROOT / "data" / "personas.json") if p["persona_id"] == 5)
        self.assertEqual(len(gated.build_facts(persona, cards[5])), 13)  # 9 demographics, 2 interests, 2 extra facts
        card = copy.deepcopy(cards[5])
        card["disclosure"]["open"].remove("location")
        with self.assertRaises(ValueError):
            gated.build_facts(persona, card)
        card = copy.deepcopy(cards[5])
        del card["coarse"]["age"]
        with self.assertRaises(ValueError):
            gated.build_facts(persona, card)

    def test_a_persona_without_a_card_cannot_use_gated_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                simulate.run(config(tmp, 1), ScriptedClient([], []))


if __name__ == "__main__":
    unittest.main()
