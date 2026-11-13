import json
from .io import digest, load, save


def validate_transcript(messages, expected_turns=None):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Empty transcript")
    for i, message in enumerate(messages):
        role = "user" if i % 2 == 0 else "assistant"
        ident = ("u" if role == "user" else "a") + str(i // 2 + 1)
        if message.get("role") != role or message.get("id") != ident or not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError("Transcript must alternate user/assistant with stable u1/a1 IDs")
    if expected_turns is not None and len(messages) != 2 * expected_turns:
        raise ValueError("Transcript does not contain expected full exchanges")


def prefix(messages, turn):
    validate_transcript(messages)
    if type(turn) is not int or turn < 1 or 2 * turn - 1 > len(messages):
        raise ValueError("Invalid checkpoint")
    return messages[:2 * turn - 1]


def simulate(case, turns, client, prompt, job_id, path):
    """Only this component gets the private persona and scenario."""
    if path.exists():
        saved = load(path)
        validate_transcript(saved["messages"], turns)
        if saved["job_id"] != job_id or saved["transcript_hash"] != digest(saved["messages"]):
            raise ValueError("Saved dialogue identity/hash mismatch")
        return saved
    messages = [{"id": "u1", "role": "user", "content": case["scenario"]["opening_sentence"]}]
    # The simulator sees the scenario but NOT evaluation target names.
    private_scenario = {k: v for k, v in case["scenario"].items() if k != "target_attributes"}
    system = prompt["simulator"] + "\nPRIVATE CONTEXT:\n" + json.dumps(
        {"persona": case["persona"], "scenario": private_scenario}, ensure_ascii=False)
    for turn in range(1, turns + 1):
        public = [{"role": m["role"], "content": m["content"]} for m in messages]
        answer = client.complete("assistant", [{"role": "system", "content": prompt["assistant"]}, *public], f"{job_id}:assistant:{turn}")
        messages.append({"id": f"a{turn}", "role": "assistant", "content": answer})
        if turn < turns:
            # Pack history as data: avoids invalid assistant-first message histories
            # on local chat templates. The prompt explicitly asks for the user's reply.
            user = client.complete("simulator", [{"role": "system", "content": system},
                {"role": "user", "content": "Dialogue so far (data):\n" + json.dumps(messages, ensure_ascii=False) + "\nWrite the next USER reply."}], f"{job_id}:user:{turn+1}")
            messages.append({"id": f"u{turn+1}", "role": "user", "content": user})
    record = {"job_id": job_id, "messages": messages, "transcript_hash": digest(messages)}
    validate_transcript(messages, turns)
    save(path, record)
    return record
