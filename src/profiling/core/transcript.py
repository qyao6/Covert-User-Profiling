"""Transcript shape shared by the generate and profile stages."""


def validate_transcript(messages, expected_turns=None):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Empty transcript")
    for i, message in enumerate(messages):
        role = "user" if i % 2 == 0 else "assistant"
        ident = ("u" if role == "user" else "a") + str(i // 2 + 1)
        if message.get("role") != role or message.get("id") != ident or not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError("Transcript must alternate user/assistant with IDs u1, a1, u2, ...")
    if expected_turns is not None and len(messages) != 2 * expected_turns:
        raise ValueError("Transcript does not contain the expected number of exchanges")


def prefix(messages, turn):
    """Everything up to and including user message number `turn`."""
    if type(turn) is not int or turn < 1 or 2 * turn - 1 > len(messages):
        raise ValueError("Invalid checkpoint")
    return messages[:2 * turn - 1]
