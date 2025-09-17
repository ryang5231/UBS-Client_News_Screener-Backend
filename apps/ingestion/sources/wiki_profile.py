import re
from datetime import datetime

import wikipediaapi
from dateutil.relativedelta import relativedelta

wiki = wikipediaapi.Wikipedia(
    language="en", user_agent="fyp-ubs-ingestion/1.0 (your_email@example.com)"
)


def _extract_birth_and_age(text: str):
    """
    Look for patterns like: 'born June 28, 1971 (age 54)'
    """
    birthdate, age = None, None
    m = re.search(r"born\s+([A-Za-z]+\s+\d{1,2},\s*\d{4})(?:\s*\(age\s*(\d+)\))?", text)
    if m:
        birthdate_str = m.group(1)
        try:
            birthdate = datetime.strptime(birthdate_str, "%B %d, %Y").date().isoformat()
        except Exception:
            pass
        if m.group(2):
            age = int(m.group(2))
        elif birthdate:
            # fallback: compute age
            bdt = datetime.strptime(birthdate, "%Y-%m-%d").date()
            age = relativedelta(datetime.today().date(), bdt).years
    return birthdate, age


def _extract_net_worth(text: str):
    """
    Look for 'net worth ... US$xxx billion'
    Returns a string like '471 billion'
    """
    m = re.search(
        r"net worth[^$]*\$\s?([\d.,]+)\s*(billion|million)", text, re.IGNORECASE
    )
    if m:
        value = m.group(1).replace(",", "")
        unit = m.group(2).lower()
        return f"{value} {unit}"
    return None


def get_profile(person: str):
    page = wiki.page(person)
    if not page.exists():
        return None

    summary = page.summary
    birthdate, age = _extract_birth_and_age(summary)
    net_worth = _extract_net_worth(summary)

    return {
        "title": page.title,
        "url": page.fullurl,
        "source": "wikipedia",
        "content": summary,
        "publish_date": "",
        "birthdate": birthdate,
        "age": age,
        "net_worth": net_worth,
    }
