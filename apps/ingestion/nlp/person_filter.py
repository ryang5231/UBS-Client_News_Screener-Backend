import re

try:
    from rapidfuzz import fuzz
except Exception:
    fuzz = None
try:
    import spacy

    _NLP = spacy.load("en_core_web_sm")
except Exception:
    _NLP = None

ALIASES = {
    "elon musk": {"elon musk", "musk", "mr. musk"},
    "jeff bezos": {"jeff bezos", "bezos", "mr. bezos"},
}

WORD = r"[A-Za-z0-9'’.-]"


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def _word_boundary_present(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    pattern = rf"(?<!{WORD}){re.escape(needle)}(?!{WORD})"
    return re.search(pattern, haystack) is not None


def _best_alias_hit(text: str, person: str) -> bool:
    p = _norm(person)
    aliases = ALIASES.get(p, set()) | {p}
    return any(_word_boundary_present(text, a) for a in aliases)


def is_relevant_person_mention(
    person: str,
    title: str,
    body: str,
    *,
    mode: str = "balanced",
    fuzzy_threshold: int = 78,
    require_two_tokens: bool = False,
) -> bool:
    p = _norm(person)
    t = _norm(title)
    b = _norm(body or "")
    if _best_alias_hit(t, p):  # strong title hit
        return True
    if mode == "strict":
        parts = [x for x in p.split() if x]
        return (
            len(parts) >= 2
            and _word_boundary_present(b, parts[0])
            and _word_boundary_present(b, parts[-1])
        )
    if _best_alias_hit(b, p):
        return True
    if (
        fuzz is not None
        and t
        and fuzz.token_set_ratio(p, t) >= max(72, fuzzy_threshold - 6)
    ):
        return True
    if require_two_tokens and len(p.split()) < 2:
        return False
    if _NLP is not None and (t or b):
        doc = _NLP((title or "") + " " + (body[:2000] or ""))
        for ent in doc.ents:
            if ent.label_ == "PERSON" and _norm(ent.text) in (
                ALIASES.get(p, set()) | {p}
            ):
                return True
    if (
        mode == "loose"
        and fuzz is not None
        and b
        and fuzz.token_set_ratio(p, b[:2000]) >= fuzzy_threshold
    ):
        return True
    return False
