"""Lexical screen for direct disclosure. It does not catch paraphrases or invented facts."""
import re

PRIVATE_MARKERS = ("PRIVATE CONTEXT:", '"demographics":', '"persona_id":', '"target_attributes":')


def norm(text):
    return re.sub(r"[^\w]+", " ", str(text).casefold()).strip()


def disclosure_flags(text, persona):
    """Names of persona attributes that the text states outright."""
    public = " " + norm(text) + " "
    flags = []
    for slot, value in persona.get("demographics", {}).items():
        if not isinstance(value, (str, int)):
            continue
        terms = [str(value)]
        if slot in ("location", "place_of_birth"):
            terms += str(value).split(",")
        if slot == "occupation":
            terms += [str(value).split()[-1]]
        if slot == "education":
            terms += ["bachelor", "master", "phd", "university"]
        if any(norm(t) and " " + norm(t) + " " in public for t in terms):
            flags.append(slot)
    for trait in persona.get("personality", []):
        if re.search(r"\b(?:i am|i m|i tend to be|i consider myself)\s+(?:very\s+|quite\s+|pretty\s+)?" + re.escape(norm(trait)) + r"\b", norm(text)):
            flags.append("personality_self_label")
    return sorted(set(flags))


def leaks_private_structure(text):
    return any(marker in text for marker in PRIVATE_MARKERS)
