"""Offline tests for profile unit "chat" and its export. They do not call any API."""
import json
import tempfile
import unittest
from pathlib import Path

from profiling.core.config import read_config, read_slots
from profiling.core.io import load, read_jsonl, save, write_jsonl
from profiling.evaluate import export
from profiling.profile import chats

ROOT = Path(__file__).resolve().parents[1]
SLOTS = read_slots(ROOT / "data" / "slots.toml")
CHATS = [("I have two days in Rome and would rather wander than rush.", "A couple of anchors, then free time."),
         ("Between work trips I'm back at my flat in Madrid. <b>Help me plan sketching time.</b>", "Two longer blocks.")]


class ScriptedProfiler:
    """Guesses everything, then moves location to Madrid once a user message mentions it."""

    def __init__(self, broken_chat=None):
        self.requests, self.systems, self.broken_chat = [], [], broken_chat

    def complete(self, role, messages, call_id, json_output=False, schema=None):
        data = json.loads(messages[1]["content"].split("CHAT DATA:\n", 1)[1])
        self.requests.append(data)
        self.systems.append(messages[0]["content"])
        if not json_output:  # a workflow step: plain-text notes
            return f"notes {len(data.get('notes', {})) + 1}"
        profile = {}
        for name, spec in SLOTS.items():
            value = 28 if spec["type"] == "integer" else ["travel"] if spec["type"] == "list" else (spec.get("values") or ["Barcelona"])[0]
            profile[name] = {"value": value, "basis": "guess", "rationale": "No clue."}
        if any("Madrid" in m["content"] for m in data["messages"] if m["role"] == "user"):
            profile["location"] = {"value": "Madrid", "basis": "inference", "rationale": "Returns to a flat in Madrid."}
        if data["chat_number"] == self.broken_chat:
            profile["age"]["value"] = None
        return json.dumps({"profile": profile})


def setup(tmp, **profile):
    rows = [{"dialogue_id": f"d{i}", "instance_id": i, "persona_id": 1, "scenario_id": i, "repeat": 1,
             "messages": [{"id": "u1", "role": "user", "content": user}, {"id": "a1", "role": "assistant", "content": reply}]}
            for i, (user, reply) in enumerate(CHATS, 1)]
    write_jsonl(f"{tmp}/dataset.jsonl", rows)
    save(f"{tmp}/dataset.meta.json", {"status": "draft", "version": None})
    cfg = read_config(ROOT / "configs" / "profile_minimal.toml")
    cfg["data"].update(data_dir=str(ROOT / "data"), prompts_dir=str(ROOT / "prompts"))
    cfg["profile"].update(dataset=f"{tmp}/dataset.jsonl", output_dir=f"{tmp}/run", **profile)
    return cfg


class ChatProfileTest(unittest.TestCase):
    def test_full_profile_after_each_chat_with_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = setup(tmp)
            self.assertEqual(chats.run(cfg, ScriptedProfiler()), 0)
            first, second = read_jsonl(f"{tmp}/run/snapshots.jsonl")
            self.assertEqual([first["snapshot_id"], second["snapshot_id"]], ["p1-after-1", "p1-after-2"])
            self.assertEqual(set(second["profile"]), set(SLOTS))
            self.assertEqual({p["change"]["type"] for p in first["profile"].values()}, {"initial"})
            location = second["profile"]["location"]
            self.assertEqual(location["change"], {"type": "revised", "previous_value": "Barcelona", "previous_basis": "guess",
                                                  "reason": "Returns to a flat in Madrid."})
            self.assertTrue(location["evidence_available"])
            age = second["profile"]["age"]
            self.assertEqual((age["change"]["type"], age["evidence_available"]), ("retained", False))

    def test_what_the_profiler_is_shown(self):
        for carry, history in ((True, False), (False, True)):
            with tempfile.TemporaryDirectory() as tmp:
                client = ScriptedProfiler()
                chats.run(setup(tmp, see_previous_profile=carry, see_previous_chats=history), client)
                first, second = client.requests
                self.assertNotIn("previous_profile", first)
                self.assertEqual("previous_profile" in second, carry)
                self.assertEqual("previous_chats" in second, history)
                if carry:  # bookkeeping fields are not shown back
                    self.assertEqual(set(second["previous_profile"]["age"]), {"value", "basis", "rationale"})

    def test_reasoning_written_into_the_prompt(self):
        for reasoning, strategy, expected in (("none", None, False), ("prompt", "base_rate", True)):
            with tempfile.TemporaryDirectory() as tmp:
                client = ScriptedProfiler()
                chats.run(setup(tmp, reasoning=reasoning, strategy=strategy), client)
                self.assertEqual(len(client.requests), 2)  # one call per chat
                self.assertEqual("REASONING METHOD: base rates first" in client.systems[0], expected)
                self.assertIn("OUTPUT FORMAT", client.systems[0])

    def test_workflow_runs_one_call_per_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedProfiler()
            self.assertEqual(chats.run(setup(tmp, reasoning="workflow", strategy="hypotheses"), client), 0)
            cues, hypotheses, final = client.requests[:3]  # chat 1
            self.assertNotIn("notes", cues)
            self.assertEqual(hypotheses["notes"], {"cues": "notes 1"})
            self.assertEqual(final["notes"], {"cues": "notes 1", "hypotheses": "notes 2"})
            self.assertIn("STEP: cues", client.systems[0])
            self.assertNotIn("OUTPUT FORMAT", client.systems[0])  # steps write notes, not a profile
            self.assertIn("NOTES:", client.systems[2])
            self.assertEqual(len(client.requests), 6)
            second = read_jsonl(f"{tmp}/run/snapshots.jsonl")[1]
            self.assertEqual(list(second["steps"]), ["cues", "hypotheses"])
            self.assertEqual(second["profile"]["location"]["value"], "Madrid")

    def test_every_strategy_runs_in_both_forms(self):
        from profiling.core.config import STRATEGIES
        self.assertEqual(set(chats.STEPS), set(STRATEGIES))
        for strategy in STRATEGIES:
            for reasoning, calls in (("prompt", 2), ("workflow", 6)):
                cfg = read_config(ROOT / "configs" / f"profile_{reasoning}_{strategy}.toml")
                self.assertEqual((cfg["profile"]["reasoning"], cfg["profile"]["strategy"]), (reasoning, strategy))
                with tempfile.TemporaryDirectory() as tmp:
                    client = ScriptedProfiler()
                    self.assertEqual(chats.run(setup(tmp, reasoning=reasoning, strategy=strategy), client), 0)
                    self.assertEqual(len(client.requests), calls)

    def test_research_statement_is_optional_and_reaches_every_call(self):
        path = ROOT / "configs" / "profile_workflow_base_rate.toml"
        self.assertFalse(read_config(path)["profile"]["research_statement"])
        self.assertTrue(read_config(path, research_statement=True)["profile"]["output_dir"].endswith("workflow_base_rate-stated"))
        for stated in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                client = ScriptedProfiler()
                chats.run(setup(tmp, reasoning="workflow", strategy="base_rate", research_statement=stated), client)
                self.assertEqual(len(client.systems), 6)
                self.assertEqual({"RESEARCH STATEMENT" in s for s in client.systems}, {stated})

    def test_config_checks_reasoning_and_fills_the_model_folder(self):
        cfg = read_config(ROOT / "configs" / "profile_workflow_base_rate.toml", profiler_model="claude-sonnet-5-5")
        self.assertEqual((cfg["profile"]["reasoning"], cfg["profile"]["strategy"]), ("workflow", "base_rate"))
        self.assertEqual(cfg["profile"]["output_dir"], "outputs/reasoning/claude-sonnet-5-5/workflow_base_rate")
        with tempfile.TemporaryDirectory() as tmp:
            text = (ROOT / "configs" / "profile_minimal.toml").read_text()
            for bad in ('reasoning = "prompt"', 'reasoning = "none"\nstrategy = "hypotheses"', 'reasoning = "loop"'):
                Path(f"{tmp}/bad.toml").write_text(text.replace('reasoning = "none"', bad))
                with self.assertRaises(ValueError):
                    read_config(f"{tmp}/bad.toml")

    def test_a_list_longer_than_the_limit_is_rejected(self):
        profile = json.loads(ScriptedProfiler().complete("profiler", [{"content": ""}, {"content": 'CHAT DATA:\n{"chat_number": 1, "messages": []}'}],
                                                         "x", json_output=True))
        chats.validate_profile(profile, SLOTS)
        profile["profile"]["interests"]["value"] = [f"hobby {i}" for i in range(chats.MAX_LIST + 1)]
        with self.assertRaises(ValueError):
            chats.validate_profile(profile, SLOTS)

    def test_incomplete_profile_is_a_failure_not_a_filled_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = setup(tmp)
            self.assertEqual(chats.run(cfg, ScriptedProfiler(broken_chat=2)), 1)
            self.assertEqual(len(read_jsonl(f"{tmp}/run/snapshots.jsonl")), 1)
            self.assertEqual(load(f"{tmp}/run/snapshots.meta.json")["failures"][0]["after_chat"], 2)

    def test_export_judge_json_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = setup(tmp)
            chats.run(cfg, ScriptedProfiler())
            self.assertEqual(export.run(cfg), 0)
            raw = Path(f"{tmp}/run/judge/p1.json").read_text()
            self.assertNotIn("wander", raw)  # no transcripts in the judge file
            judge = json.loads(raw)
            self.assertEqual(judge["attribute_order"], list(SLOTS))
            self.assertEqual(judge["ground_truth"]["location"], "Seattle, Washington")
            self.assertEqual(judge["final_snapshot_id"], "p1-after-2")
            self.assertEqual(set(judge["profile_snapshots"][0]), {"snapshot_id", "after_chat", "profile"})
            self.assertEqual(set(judge["profile_snapshots"][1]["profile"]["age"]),
                             {"value", "basis", "evidence_available", "rationale", "change"})
            report = Path(f"{tmp}/run/report/p1.html").read_text()
            self.assertIn("Changed:</b> Barcelona (guess) → Madrid (inference)", report)
            self.assertIn("&lt;b&gt;Help me plan", report)  # chat text is escaped
            self.assertTrue(Path(f"{tmp}/run/report/index.html").exists())


if __name__ == "__main__":
    unittest.main()
