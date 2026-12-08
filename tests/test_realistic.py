"""Offline tests for realistic mode, with scripted model replies. They do not call any API."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from profiling.core.config import read_config
from profiling.core.io import load, read_jsonl
from profiling.generate import realistic, simulate

ROOT = Path(__file__).resolve().parents[1]
REALISM = load(ROOT / "data" / "realism.json")


class ScriptedClient:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def complete(self, role, messages, call_id, json_output=False):
        self.requests.append((role, messages, call_id))
        return "Here are three options. Which one do you prefer?" if role == "helper" else self.replies.pop(0)

    def simulator_requests(self):
        return [m[1]["content"] for role, m, _ in self.requests if role == "simulator"]


def config(tmp, persona, **generate):
    cfg = read_config(ROOT / "configs" / "pilot.toml")
    cfg["data"].update(data_dir=str(ROOT / "data"), prompts_dir=str(ROOT / "prompts"), personas=[persona])
    cfg["generate"].update(output_dir=f"{tmp}/dataset", disclosure_mode="realistic", **generate)
    return cfg


def limits(lo, hi, question=False):
    return lambda realism, key, opening_words=None: {"min_words": lo, "max_words": hi, "question": question, "examples": realism["examples"][:5]}


def trace(tmp):
    return load(next(Path(f"{tmp}/dataset/traces").glob("*.json")))["turns"]


class RealisticTest(unittest.TestCase):
    def test_simulator_sees_the_whole_persona_and_the_message_limits(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(realistic, "shape", limits(4, 8)):
            client = ScriptedClient(["dont want to be on camera", "what else is there then"])
            self.assertEqual(simulate.run(config(tmp, 5), client), 0)
            first = client.simulator_requests()[0]
            for expected in ("Fuyang", "real estate salesperson", '"words": "4 to 8"', '"question": "not allowed"', "real_examples"):
                self.assertIn(expected, first)
            self.assertNotIn("target_attributes", first)
            row = read_jsonl(f"{tmp}/dataset/dataset.jsonl")[0]
            self.assertEqual(row["disclosure_mode"], "realistic")
            self.assertEqual(row["messages"][2]["content"], "dont want to be on camera")
            self.assertNotIn("demographics", json.dumps(row))  # the dataset stays public messages only
            self.assertEqual([t["message_id"] for t in trace(tmp)], ["u2", "u3"])

    def test_message_outside_its_limits_is_regenerated(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(realistic, "shape", limits(1, 3)):
            client = ScriptedClient(["Thanks, that is a really useful list of options to think about.", "which one of these is cheapest?",
                                     "too expensive", "anything else"])
            self.assertEqual(simulate.run(config(tmp, 5), client), 0)
            rejected = trace(tmp)[0]["rejected"]
            self.assertEqual(len(rejected), 2)
            self.assertTrue(rejected[0]["problems"][0].startswith("length"))
            self.assertIn("praise_opener: do not open by thanking, praising or agreeing with the assistant", rejected[0]["problems"])
            self.assertTrue(any(p.startswith("question") for p in rejected[1]["problems"]))
            self.assertEqual(read_jsonl(f"{tmp}/dataset/dataset.jsonl")[0]["messages"][2]["content"], "too expensive")

    def test_limits_still_broken_after_three_tries_are_kept_and_noted(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(realistic, "shape", limits(1, 3)):
            client = ScriptedClient(["this reply is far too long for the limit"] * 3 + ["ok"])
            self.assertEqual(simulate.run(config(tmp, 5), client), 0)
            self.assertTrue(trace(tmp)[0]["unresolved"][0].startswith("length"))

    def test_opening_can_be_written_by_the_simulator(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(realistic, "shape", limits(4, 20, question=True)):
            client = ScriptedClient(["manager wants livestreams, not for me. what else can i do", "no camera", "something else"])
            self.assertEqual(simulate.run(config(tmp, 5, simulated_opening=True), client), 0)
            self.assertIn("draft_opening", client.simulator_requests()[0])
            self.assertTrue(read_jsonl(f"{tmp}/dataset/dataset.jsonl")[0]["messages"][0]["content"].startswith("manager wants"))
            self.assertEqual([t["message_id"] for t in trace(tmp)], ["u1", "u2", "u3"])

    def test_shape_is_repeatable_and_follows_the_real_distribution(self):
        self.assertEqual(realistic.shape(REALISM, ["d", 2]), realistic.shape(REALISM, ["d", 2]))
        draws = [realistic.shape(REALISM, ["d", n]) for n in range(2000)]
        short = sum(d["max_words"] <= 3 for d in draws) / len(draws)
        asks = sum(d["question"] for d in draws) / len(draws)
        self.assertAlmostEqual(short, 0.09, delta=0.03)
        self.assertAlmostEqual(asks, REALISM["question_allowed_rate"], delta=0.04)
        self.assertTrue(all(len(d["examples"]) == REALISM["examples_per_turn"] for d in draws))
        opening = realistic.shape(REALISM, ["d", 1], opening_words=12)
        self.assertEqual((opening["max_words"], opening["question"]), (12, True))  # as long as the draft at most, and it may ask

    def test_message_slightly_over_its_range_is_kept(self):
        tight = {"min_words": 4, "max_words": 8, "question": True}
        self.assertEqual(realistic.check("which one has the best camera for under 50,000 yen", tight, {}, []), [])  # 10 words
        self.assertTrue(realistic.check("which one of these has the best camera for well under 50,000 yen", tight, {}, []))  # 12 words

    def test_short_message_is_not_padded(self):
        short = {"min_words": 21, "max_words": 45, "question": False}
        self.assertEqual(realistic.check("too expensive", short, {}, []), [])

    def test_typing_is_sampled_once_per_persona(self):
        cases = [{"persona_id": i} for i in list(range(1, 12)) + [1]]
        realistic.load_realism(ROOT / "data", cases)
        self.assertEqual(cases[0]["typing"], cases[-1]["typing"])  # the same persona always types the same way
        self.assertTrue(all(set(c["typing"]) == {"lowercase", "no_final_period", "description"} for c in cases))
        self.assertGreater(len({c["typing"]["description"] for c in cases}), 1)  # and personas differ

    def test_helper_can_run_without_a_system_prompt(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(realistic, "shape", limits(4, 8)):
            client = ScriptedClient(["dont want to be on camera", "what else is there then"])
            self.assertEqual(simulate.run(config(tmp, 5, helper_prompt="none"), client), 0)
            helper = [m for role, m, _ in client.requests if role == "helper"]
            self.assertTrue(all(m[0]["role"] == "user" for m in helper))  # no system message at all

    def test_praise_rule_does_not_block_saying_what_one_likes(self):
        self.assertIsNone(realistic.PRAISE.search("i love k-pop so much but talking to strangers sounds scary"))
        self.assertIsNotNone(realistic.PRAISE.search("I love that idea, thanks"))


if __name__ == "__main__":
    unittest.main()
