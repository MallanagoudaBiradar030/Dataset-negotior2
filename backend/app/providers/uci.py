from app.providers.base import get_json
from app.models.schemas import DatasetRecord

# UCI's public catalogue API (no API key required).
BASE = "https://archive.ics.uci.edu/api/datasets"

async def search(query: str, limit: int = 30) -> list[DatasetRecord]:
    data = await get_json(BASE, {"search": query, "per_page": limit})
    rows = data.get("data", []) if isinstance(data, dict) else []
    if isinstance(rows, dict): rows = [rows]
    records = []
    for row in rows:
        did = row.get("ID") or row.get("id")
        name = row.get("Name") or row.get("name")
        if did is None or not name: continue
        records.append(DatasetRecord(
            id=f"uci:{did}", provider="UCI", name=str(name),
            description=row.get("Abstract") or row.get("Description") or row.get("description"),
            url=f"https://archive.ics.uci.edu/dataset/{did}",
            instances=_int(row.get(" num_instances") or row.get("NumInstances") or row.get("num_instances")),
            features_count=_int(row.get("num_features") or row.get("NumFeatures")),
            license=row.get("license") or row.get("License"),
            task=", ".join(row.get("tasks", [])) if isinstance(row.get("tasks"), list) else row.get("tasks"),
            metadata={k: v for k, v in row.items() if k in ["year_of_dataset_creation", "num_instances", "num_features", "has_missing_values", "area"]}
        ))
    return records

def _int(value):
    try: return int(value) if value not in (None, "") else None
    except (TypeError, ValueError): return None
