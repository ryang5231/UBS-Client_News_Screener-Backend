import re
from datetime import datetime

import wikipedia
from dateutil.relativedelta import relativedelta


def _extract_birth_and_age(text: str):
    """
    Look for patterns like:
    - 'born June 28, 1971 (age 54)'
    - 'born 1969'
    - 'born June 1971'
    """
    birthdate, age = None, None

    # Pattern 1: Full date with optional age - "born June 28, 1971 (age 54)"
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
            bdt = datetime.strptime(birthdate, "%Y-%m-%d").date()
            age = relativedelta(datetime.today().date(), bdt).years
        return birthdate, age

    # Pattern 2: Just year - "born 1969"
    m = re.search(r"born\s+(\d{4})", text)
    if m:
        year = m.group(1)
        birthdate = f"{year}-01-01"  # Use Jan 1 as placeholder
        # Calculate approximate age
        age = datetime.today().year - int(year)
        return birthdate, age

    # Pattern 3: Month and year - "born June 1971"
    m = re.search(r"born\s+([A-Za-z]+\s+\d{4})", text)
    if m:
        date_str = m.group(1)
        try:
            birthdate = datetime.strptime(date_str, "%B %Y").date().isoformat()
            year = int(date_str.split()[-1])
            age = datetime.today().year - year
        except Exception:
            pass
        return birthdate, age

    return birthdate, age


def _extract_net_worth(text: str):
    """
    Look for various net worth patterns:
    - 'net worth ... US$xxx billion'
    - 'worth $xxx billion'
    - 'billionaire' (indicates at least $1B but no specific amount)
    Returns a string like '471 billion' or 'billionaire (amount not specified)'
    """
    # Pattern 1: Explicit net worth with amount
    m = re.search(
        r"net worth[^$]*\$\s?([\d.,]+)\s*(billion|million)", text, re.IGNORECASE
    )
    if m:
        value = m.group(1).replace(",", "")
        unit = m.group(2).lower()
        return f"{value} {unit}"

    # Pattern 2: "worth $X billion/million"
    m = re.search(r"worth[^$]*\$\s?([\d.,]+)\s*(billion|million)", text, re.IGNORECASE)
    if m:
        value = m.group(1).replace(",", "")
        unit = m.group(2).lower()
        return f"{value} {unit}"

    # Pattern 3: Just mentions billionaire/millionaire
    if re.search(r"\bbillionaire\b", text, re.IGNORECASE):
        return "billionaire (amount not specified)"
    if re.search(r"\bmillionaire\b", text, re.IGNORECASE):
        return "millionaire (amount not specified)"

    return None


def get_profile(person: str):
    """
    Retrieves Wikipedia profile information for a person.
    Uses search to find the correct page title first.
    """
    if not person:
        return None

    try:
        # First, search for the person to get the correct page title
        search_results = wikipedia.search(person, results=5)

        if not search_results:
            print(f"No search results found for: {person}")
            return None

        # Try each search result until we find a valid page
        for result in search_results:
            try:
                page = wikipedia.page(result, auto_suggest=False)
                summary = page.summary

                # Extract information
                birthdate, age = _extract_birth_and_age(summary)
                net_worth = _extract_net_worth(summary)

                return {
                    "title": page.title,
                    "url": page.url,
                    "source": "wikipedia",
                    "content": summary,
                    "publish_date": "",
                    "birthdate": birthdate,
                    "age": age,
                    "net_worth": net_worth,
                    "search_term": person,
                    "matched_title": result,
                }

            except wikipedia.exceptions.DisambiguationError as e:
                # If we hit a disambiguation page, try the first option
                print(f"Disambiguation for '{result}'. Options: {e.options[:3]}")
                if e.options:
                    try:
                        page = wikipedia.page(e.options[0], auto_suggest=False)
                        summary = page.summary
                        birthdate, age = _extract_birth_and_age(summary)
                        net_worth = _extract_net_worth(summary)

                        return {
                            "title": page.title,
                            "url": page.url,
                            "source": "wikipedia",
                            "content": summary,
                            "publish_date": "",
                            "birthdate": birthdate,
                            "age": age,
                            "net_worth": net_worth,
                            "disambiguation_note": f"Selected from: {e.options[:3]}",
                        }
                    except Exception:
                        continue

            except wikipedia.exceptions.PageError:
                # This search result didn't work, try the next one
                continue

            except Exception as e:
                print(f"Error with result '{result}': {e}")
                continue

        # If we've exhausted all search results
        print(f"No valid Wikipedia page found for: {person}")
        return None

    except Exception as e:
        print(f"Error retrieving profile for {person}: {e}")
        return None
