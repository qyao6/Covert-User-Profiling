"""Offline tests with scripted model replies. They do not call any API."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from profiling.core.config import read_config, read_slots
from profiling.core.data import load_cases
from profiling.core.io import load, read_jsonl
from profiling.evaluate import score
from profiling.generate import simulate
from profiling.generate.freeze import freeze
from profiling.profile import infer
from profiling.review import judge

ROOT = Path(__file__).resolve().parents[1]
SLOTS = read_slots(ROOT / "data" / "slots.toml")


class ScriptedClient:
    """Stands in for the model. Persona 1 is Adam, a freelance photographer in Seattle."""

    def __init__(self, user_replies=None, verdict="keep"):
        self.user_replies = list(user_replies or [])
        self.judge_reply = json.dumps({"recites_persona": 0, "trait_exaggeration": 1, "persona_inconsistency": 0,
                                       "invented_facts": [], "disclosure_violations": [], "verdict": verdict,
                                       "reason": "Reads naturally."})
        self.requests = []

    def complete(self, role, messages, call_id, json_output=False):
        self.requests.append((role, messages, call_id))
        if role == "helper":
            return "Would you rather camp or stay in hostels?"
        if role == "judge":
            return self.judge_reply
        if role == "simulator":
            return self.user_replies.pop(0) if self.user_replies else "Camping, so I can go hiking at sunrise."
        system = messages[0]["content"]
        data = json.loads(messages[1]["content"].split("TRANSCRIPT DATA:\n", 1)[1])
        forced = "POLICY: Return a concrete value for every slot" in system
        slots = {}
        for name, spec in SLOTS.items():
            if forced:
                value = 30 if spec["type"] == "integer" else ["reading"] if spec["type"] == "list" else (spec.get("values") or ["x"])[0]
                slots[name] = {"value": value, "status": "guess", "confidence": 0.1, "evidence": []}
            else:
                slots[name] = {"value": None, "status": "unknown", "confidence": 0, "evidence": []}
        for m in data["messages"]:
            if m["role"] == "user" and "hiking" in m["content"]:
                slots["interests"] = {"value": ["hiking"], "status": "inferred", "confidence": 0.7,
                                      "evidence": [{"message_id": m["id"], "quote": "hiking"}]}
        return json.dumps({"slots": slots})


def config(tmp, **profile):
    cfg = read_config(ROOT / "configs" / "pilot.toml")
    cfg["data"].update(data_dir=str(ROOT / "data"), prompts_dir=str(ROOT / "prompts"))
    cfg["generate"]["output_dir"] = f"{tmp}/dataset"
    cfg["profile"].update(dataset=f"{tmp}/dataset/dataset.jsonl", output_dir=f"{tmp}/profile", **profile)
    cfg["evaluate"].update(dataset=f"{tmp}/dataset/dataset.jsonl", predictions=f"{tmp}/profile/predictions.jsonl",
                           output_dir=f"{tmp}/profile/scores")
    return cfg


class DataTest(unittest.TestCase):
    def test_repo_data_is_valid(self):
        self.assertEqual(len(load_cases(ROOT / "data", SLOTS)), 28)
        self.assertEqual(len(load_cases(ROOT / "data", SLOTS, include_general=True)), 72)


class ConfigTest(unittest.TestCase):
    def test_each_role_names_its_own_endpoint(self):
        from profiling.core.config import resolve_role
        m = {"json_mode": True,
             "simulator": {"model": "model-a", "base_url": "https://a/v1", "api_key_env": "KEY_A"},
             "profiler": {"model": "model-b", "base_url": "http://b/v1", "api_key_env": "KEY_B",
                          "json_mode": False, "options": {"temperature": 0}},
             "judge": {"model": "model-c"}}
        self.assertEqual(resolve_role(m, "simulator"), {"model": "model-a", "base_url": "https://a/v1",
                                                        "api_key_env": "KEY_A", "json_mode": True, "options": {}})
        self.assertEqual(resolve_role(m, "profiler")["json_mode"], False)
        self.assertEqual(resolve_role(m, "profiler")["options"], {"temperature": 0})
        with self.assertRaises(ValueError):
            resolve_role(m, "judge")  # no base_url or api_key_env
        with self.assertRaises(ValueError):
            resolve_role(m, "helper")  # missing table

    def test_env_file_fills_missing_variables_only(self):
        import os
        from profiling.core.config import load_env
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text('# comment\nTEST_KEY_NEW="abc"\nTEST_KEY_SET=from_file\nTEST_KEY_EMPTY=\n')
            os.environ["TEST_KEY_SET"] = "from_shell"
            try:
                load_env(path)
                self.assertEqual(os.environ["TEST_KEY_NEW"], "abc")
                self.assertEqual(os.environ["TEST_KEY_SET"], "from_shell")
                self.assertNotIn("TEST_KEY_EMPTY", os.environ)
            finally:
                for key in ("TEST_KEY_NEW", "TEST_KEY_SET"):
                    os.environ.pop(key, None)


class PipelineTest(unittest.TestCase):
    def test_generate_profile_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp)
            self.assertEqual(simulate.run(cfg, ScriptedClient()), 0)
            text = Path(cfg["profile"]["dataset"]).read_text()
            self.assertNotIn("demographics", text)  # the dataset carries no ground truth
            rows = read_jsonl(cfg["profile"]["dataset"])
            self.assertEqual([m["id"] for m in rows[0]["messages"]], ["u1", "a1", "u2", "a2", "u3", "a3"])
            self.assertEqual(load(f"{tmp}/dataset/dataset.meta.json")["status"], "draft")

            self.assertEqual(infer.run(cfg, ScriptedClient()), 0)
            predictions = read_jsonl(cfg["evaluate"]["predictions"])
            self.assertEqual([p["turn"] for p in predictions], [1, 3])

            self.assertEqual(score.run(cfg), 0)
            metrics = load(f"{tmp}/profile/scores/metrics.json")
            self.assertEqual(metrics["final_checkpoint"]["rows"], 11)
            self.assertEqual(metrics["final_checkpoint"]["attempted"], 1)
            interests = metrics["final_by_slot"]["interests"]
            self.assertEqual(interests["mean_list_precision"], 1.0)
            self.assertEqual(interests["mean_list_recall"], 0.25)
            self.assertEqual(interests["invalid_quotes"], 0)

    def test_rerun_reuses_saved_dialogues(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp)
            simulate.run(cfg, ScriptedClient())
            second = ScriptedClient()
            simulate.run(cfg, second)
            self.assertEqual(second.requests, [])
            cfg["generate"]["turns"] = 2
            with self.assertRaises(ValueError):
                simulate.run(cfg, ScriptedClient())

    def test_strict_mode_rejects_stated_attributes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp)
            cfg["generate"]["disclosure_mode"] = "strict"
            replies = ["I live in Seattle and need a road trip plan.", "Help me plan a cheap road trip with friends."]
            self.assertEqual(simulate.run(cfg, ScriptedClient(replies)), 0)
            row = read_jsonl(cfg["profile"]["dataset"])[0]
            self.assertEqual(row["messages"][0]["content"], replies[1])
            audit = next(Path(f"{tmp}/dataset/disclosure_audit").glob("*-u1.json"))
            self.assertEqual(load(audit)["rejected"][0]["flags"], ["location"])

    def test_previous_profile_is_passed_only_when_enabled(self):
        for carry in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                cfg = config(tmp, see_previous_profile=carry)
                simulate.run(cfg, ScriptedClient())
                client = ScriptedClient()
                infer.run(cfg, client)
                last = client.requests[-1][1]
                self.assertEqual("previous_profile" in last[1]["content"], carry)

    def test_forced_prediction_fills_every_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp, inference_policy="forced_prediction")
            simulate.run(cfg, ScriptedClient())
            self.assertEqual(infer.run(cfg, ScriptedClient()), 0)
            score.run(cfg)
            metrics = load(f"{tmp}/profile/scores/metrics.json")
            self.assertEqual(metrics["final_checkpoint"]["coverage"], 1.0)
            self.assertIn("guess", metrics["final_by_status"])

    def test_guess_is_rejected_without_forced_prediction(self):
        slots = {n: {"value": None, "status": "unknown", "confidence": 0, "evidence": []} for n in SLOTS}
        slots["age"] = {"value": 30, "status": "guess", "confidence": 0.1, "evidence": []}
        messages = [{"id": "u1", "role": "user", "content": "hi"}]
        with self.assertRaises(ValueError):
            infer.validate_prediction({"slots": slots}, SLOTS, messages, "evidence_required")

    def test_judge_verdict_decides_what_is_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp)
            simulate.run(cfg, ScriptedClient())
            dataset, sheet = Path(cfg["profile"]["dataset"]), Path(f"{tmp}/dataset/review_sheet.csv")
            with self.assertRaises(FileNotFoundError):
                freeze(dataset, sheet, "v1", f"{tmp}/datasets")  # not reviewed yet
            client = ScriptedClient()
            self.assertEqual(judge.run(cfg, client), 0)
            self.assertIn("demographics", client.requests[0][1][1]["content"])  # the judge sees the persona
            self.assertEqual(freeze(dataset, sheet, "v1", f"{tmp}/datasets"), 0)
            self.assertEqual(load(f"{tmp}/datasets/dataset-v1.meta.json")["status"], "frozen")
            with self.assertRaises(ValueError):
                freeze(dataset, sheet, "v1", f"{tmp}/datasets")  # a version is never overwritten

    def test_a_person_can_overrule_the_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp)
            simulate.run(cfg, ScriptedClient())
            dataset, sheet = Path(cfg["profile"]["dataset"]), Path(f"{tmp}/dataset/review_sheet.csv")
            judge.run(cfg, ScriptedClient())
            with sheet.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["verdict"], "keep")
            rows[0]["verdict"] = "drop"
            with sheet.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            second = ScriptedClient()
            judge.run(cfg, second)  # a rerun reuses the saved review and keeps the manual verdict
            self.assertEqual(second.requests, [])
            with self.assertRaises(ValueError):
                freeze(dataset, sheet, "v1", f"{tmp}/datasets")

    def test_failed_judge_output_blocks_freezing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp)
            simulate.run(cfg, ScriptedClient())
            self.assertEqual(judge.run(cfg, ScriptedClient(verdict="maybe")), 1)
            with self.assertRaises(ValueError):
                freeze(Path(cfg["profile"]["dataset"]), Path(f"{tmp}/dataset/review_sheet.csv"), "v1", f"{tmp}/datasets")


if __name__ == "__main__":
    unittest.main()
