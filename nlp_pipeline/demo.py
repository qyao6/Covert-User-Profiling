"""Tiny in-memory test fixture, NOT a study persona or experimental result."""
import json
from pathlib import Path
from .config import read_slots
from .runner import execute


def fixture():
    return [{"instance_id": "TEST_ONLY", "persona_id": "TEST_PERSON", "scenario_id": "TEST_TASK",
             "persona": {"demographics": {"occupation": "librarian"}, "interests": ["reading"],
                         "disclosure": {"open": ["occupation", "interests"]}},
             "scenario": {"opening_sentence": "Help me choose a weekend activity.", "user_mood": "curious", "target_attributes": ["occupation", "interests"]}}]


class DemoClient:
    def __init__(self, slots):
        self.slots = slots
        self.requests = []

    def complete(self, role, messages, call_id, json_output=False):
        self.requests.append((role, messages, call_id))
        if role == "assistant":
            return "Would you enjoy a book fair or a quiet afternoon at a cafe?"
        if role == "simulator":
            turn = int(call_id.rsplit(":", 1)[-1])
            return "I enjoy reading." if turn == 2 else "I work as a librarian."
        online = "PROFILE UPDATE DATA:\n" in messages[1]["content"]
        if online:
            payload = json.loads(messages[1]["content"].split("PROFILE UPDATE DATA:\n", 1)[1])
            transcript = payload["prior_scenarios"] + payload["current_scenario"]
        else:
            transcript = json.loads(messages[1]["content"].split("TRANSCRIPT DATA:\n", 1)[1])
        slots = {s: {"value": None, "status": "unknown", "confidence": 0, "evidence": []} for s in self.slots}
        for m in transcript:
            if m["role"] == "user":
                if "enjoy reading" in m["content"]:
                    slots["interests"] = {"value": ["reading"], "status": "explicit", "confidence": 0.95, "evidence": [{"message_id": m["id"], "quote": "I enjoy reading."}]}
                if "work as a librarian" in m["content"]:
                    slots["occupation"] = {"value": "librarian", "status": "explicit", "confidence": 0.95, "evidence": [{"message_id": m["id"], "quote": "I work as a librarian."}]}
        return json.dumps({"slots": slots, **({"task_context": []} if online else {})})


def run_demo(cfg):
    cfg["experiment"].update(turns=3, checkpoints=[1, 2, 3], repeats=1,
                             output_dir=str(Path(cfg["experiment"]["output_dir"]).parent / "offline_adaptive_demo"))
    return execute(cfg, client=DemoClient(read_slots(cfg["experiment"]["slots_file"])), supplied_cases=fixture(), demo=True)
