import json
from datetime import datetime
from seleniumbase import SB

# --- Constants ---
DATA_FIELDS = {
    "relatedEntities": {"iterate_all": True, "attrs": ["name", "relationshipType"]},
    "industries": True,
    "numberOfChildren": True,
    "source": True,
    "personLists": {"iterate_all": False, "attrs": ["year", "month", "age", "bios"]},
    "deceased": True,
}

NET_WORTH_DATA_FIELDS = "rank,uri,finalWorth,estWorthPrev"
NET_WORTH_KEYS = ["finalWorth", "estWorthPrev"]


class ForbesScraper:
    def __init__(self, headless=True):
        self.headless = headless
        self.sb_context = None  # The Context Manager Wrapper
        self.driver = None  # The Actual Browser Driver

    def __enter__(self):
        # 1. Initialize the Context Manager
        self.sb_context = SB(uc=True, headless=self.headless)
        # 2. Enter it and CAPTURE the driver object (Fixes 'AttributeError')
        self.driver = self.sb_context.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 3. Clean exit using the wrapper
        if self.sb_context:
            self.sb_context.__exit__(exc_type, exc_val, exc_tb)

    def find_profile(self, person_name):
        if not self.driver:
            raise RuntimeError(
                "Scraper not initialized. Use 'with ForbesScraper() as scraper:'"
            )

        sb = self.driver

        query = person_name.lower().strip().replace(" ", "-")

        profile_url = f"https://www.forbes.com/forbesapi/person/{query}"
        # This URL returns a massive JSON of ALL billionaires
        net_worth_url = f"https://www.forbes.com/forbesapi/person/rtb/0/-estWorthPrev/true.json?fields={NET_WORTH_DATA_FIELDS}"

        result = {"dataSource": "forbes", "timeRetrieved": str(datetime.now())}

        # --- 1. Fetch Profile Data ---
        try:
            # print(f"[Forbes] Fetching profile: {profile_url}")
            sb.open(profile_url)
            sb.activate_cdp_mode(profile_url)
            sb.sleep(2)

            json_text = sb.cdp.evaluate("document.body.innerText")

            prev_json = json_text

            if json_text.strip().startswith("{"):
                data = json.loads(json_text)
                person_info = data.get("person")
                if person_info:
                    self._extract_fields(person_info, result)
                    print("done person")

        except Exception as e:
            print(f"[Forbes] Error fetching profile for {person_name}: {e}")

        # --- 2. Fetch Net Worth Data ---
        try:
            # print(f"[Forbes] Fetching net worth: {net_worth_url}")
            sb.cdp.open(net_worth_url)
            sb.sleep(3)  # Give it time, the file is 10MB+

            json_text = sb.execute_script("""
                return document.querySelector('pre') ? document.querySelector('pre').textContent : document.body.textContent;
            """)

            print(json_text == prev_json)

            if json_text.strip().startswith("{"):
                net_worth_data = json.loads(json_text)
                self._extract_net_worth(net_worth_data, query, result)

        except Exception as e:
            print(f"[Forbes] Error fetching net worth for {person_name}: {e}")

        return result

    def _extract_fields(self, person_info, result):
        for key, extraction_info in DATA_FIELDS.items():
            if isinstance(extraction_info, dict):
                result[key] = {}
                attrs = extraction_info["attrs"]
                if extraction_info["iterate_all"]:
                    records = person_info.get(key, [])
                    if records:
                        for record in records:
                            for attr in attrs:
                                result[key][attr] = record.get(attr, "")
                else:
                    if person_info.get(key):
                        record = person_info[key][0]
                        for attr in attrs:
                            result[key][attr] = record.get(attr, "")
            elif isinstance(extraction_info, bool) and extraction_info:
                result[key] = str(person_info.get(key, ""))

        print("reached")

    def _extract_net_worth(self, data, query, result):
        lists = data.get("personList", {}).get("personsLists", [])
        for item in lists:
            # FIX 3: Ensure exact match on URI (both sides are now lowercase)
            if item.get("uri") == query:
                for key in NET_WORTH_KEYS:
                    val = item.get(key)
                    if val is not None:
                        # Convert numbers to human-readable strings if needed
                        if isinstance(val, (int, float)):
                            if val >= 1000:
                                val = f"{val / 1000:.2f}B USD"
                            elif val >= 1:
                                val = f"{val:.2f}M USD"
                        result[key] = val
                break

        # Debugging helper
        # if not found_match:
        #     print(f"[Forbes] Warning: No net worth found for URI '{query}'")


# --- Standalone Test ---
if __name__ == "__main__":
    with ForbesScraper(headless=True) as scraper:
        print("Searching for Elon Musk...")
        profile = scraper.find_profile("Elon Musk")
        print(json.dumps(profile, indent=2))
