from datetime import datetime
import requests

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


def find_forbes_profile(person_name):
    """
    Returns the first Forbes.com result for the given person,
    or None if no result is found.
    """
    query = person_name.replace(" ", "-")
    url = f"https://www.forbes.com/forbesapi/person/{query}"

    req1 = requests.get(url)
    req1.raise_for_status()
    data = req1.json()

    result = {"dataSource": "forbes", "timeRetrieved": str(datetime.now())}
    person_info = data["person"]
    if req1.status_code == 200 and person_info:
        for key in DATA_FIELDS.keys():
            extraction_info = DATA_FIELDS[key]

            if isinstance(extraction_info, dict):
                result[key] = {}
                attrs_required = extraction_info["attrs"]
                if extraction_info["iterate_all"]:
                    all_records = person_info.get(key, [])
                    for record in all_records:
                        for attr in attrs_required:
                            result[key][attr] = record.get(attr, "")
                else:
                    record = person_info[key][0]
                    for attr in attrs_required:
                        result[key][attr] = record[attr]

            elif isinstance(extraction_info, bool) and extraction_info:
                result[key] = str(person_info.get(key, ""))

    real_time_net_worth_url = f"https://www.forbes.com/forbesapi/person/rtb/0/-estWorthPrev/true.json?fields={NET_WORTH_DATA_FIELDS}"
    req2 = requests.get(real_time_net_worth_url)
    req2.raise_for_status()
    net_worth_data = req2.json()["personList"]["personsLists"]
    for net_worth_info in net_worth_data:
        if net_worth_info.get("uri", "") == query:
            for key in net_worth_info.keys():
                if key == "uri":
                    continue
                else:
                    data_field = net_worth_info.get(key, "")
                    if data_field:
                        if key in NET_WORTH_KEYS:
                            if isinstance(data_field, float) or isinstance(
                                data_field, int
                            ):
                                if int(data_field / 1000) > 0:
                                    data_field = (
                                        str(round(data_field / 1000, 2)) + "B USD"
                                    )
                                elif int(data_field / 100) > 0:
                                    data_field = (
                                        str(round(data_field / 100, 2)) + "M USD"
                                    )
                        result[key] = data_field
            break

    return result


# print(find_forbes_profile("elon musk"))
