from urllib.parse import quote
from app.providers.base import get_json
from app.models.schemas import DatasetRecord

BASE = "https://www.openml.org/api/v1/json/data/list"

async def search(query: str, limit: int = 30) -> list[DatasetRecord]:
    # OpenML's documented data/list route supports data_name and limit path filters.
    url = f"{BASE}/data_name/{quote(query, safe='')}/limit/{limit}"
    data = await get_json(url)
    root = data.get("data", {}) if isinstance(data, dict) else {}
    rows = root.get("dataset", []) or []
    if isinstance(rows, dict): rows = [rows]
    records = []
    for row in rows:
        did = row.get("did")
        if did is None: continue
        records.append(DatasetRecord(
            id=f"openml:{did}", provider="OpenML", name=str(row.get("name") or f"Dataset {did}"),
            description=row.get("description"), url=f"https://www.openml.org/d/{did}",
            instances=_int(row.get("NumberOfInstances")), features_count=_int(row.get("NumberOfFeatures")),
            target=row.get("default_target_attribute"),
            task="classification" if row.get("NumberOfClasses") not in (None, "0", 0) else None,
            metadata={k: row.get(k) for k in ["format", "status", "visibility", "version", "NumberOfClasses", "NumberOfMissingValues"] if row.get(k) is not None}
        ))
    return records

def _int(value):
    try: return int(value) if value not in (None, "") else None
    except (TypeError, ValueError): return None
