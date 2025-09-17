def is_relevant_person_mention(
    person: str,
    title: str,
    body: str,
    *,
    headers: str = "",
    **kwargs,
) -> bool:
    """
    Simple filter:
    Return True if the person's full name OR any token from it
    appears in the title, headers, or body (case-insensitive).
    """
    p = (person or "").strip().lower()
    if not p:
        return False

    tokens = [tok for tok in p.split() if tok]

    t = (title or "").lower()
    b = (body or "").lower()
    h = (headers or "").lower()

    haystack = " ".join([t, b, h])

    # Full match OR token match
    if p in haystack:
        return True
    return any(tok in haystack for tok in tokens)
