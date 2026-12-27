import asyncio
from urllib.parse import quote
from app.providers.base import get_json
from app.models.schemas import DatasetRecord

BASE = "https://www.openml.org/api/v1/json/data/list"
DETAIL_BASE = "https://www.openml.org/api/v1/json"

async def _detail(did: int):
    async def safe(url):
        try: return await get_json(url)
        except Exception: return {}
    description, qualities = await asyncio.gather(
        safe(f"{DETAIL_BASE}/data/{did}"),
        safe(f"{DETAIL_BASE}/data/qualities/{did}"),
    )
    desc = description.get("data_set_description") or description.get("data") or {}
    quality_rows = (qualities.get("data_qualities") or {}).get("quality") or []
    quality = {x.get("name"): x.get("value") for x in quality_rows if x.get("name")}
    return desc, quality

async def search(query: str, limit: int = 30) -> list[DatasetRecord]:
    # OpenML's documented data/list route supports data_name and limit path filters.
    url = f"{BASE}/data_name/{quote(query, safe='')}/limit/{limit}"
    data = await get_json(url)
    root = data.get("data", {}) if isinstance(data, dict) else {}
    rows = root.get("dataset", []) or []
    if isinstance(rows, dict): rows = [rows]
    async def normalize(row, index):
        did = row.get("did")
        if did is None: return None
        desc, quality = await _detail(did) if index < 10 else ({}, {})
        def val(*keys):
            for key in keys:
                if row.get(key) not in (None, ""): return row.get(key)
                if desc.get(key) not in (None, ""): return desc.get(key)
                if quality.get(key) not in (None, ""): return quality.get(key)
            return None
        instances = _int(val("NumberOfInstances"))
        feature_count = _int(val("NumberOfFeatures"))
        target = val("default_target_attribute")
        classes = _int(val("NumberOfClasses"))
        task = "classification" if classes and classes > 0 else None
        return DatasetRecord(
            id=f"openml:{did}", provider="OpenML", name=str(row.get("name") or desc.get("name") or f"Dataset {did}"),
            description=desc.get("description") or row.get("description"),
            url=f"https://www.openml.org/d/{did}",
            instances=instances, features_count=feature_count, target=target, task=task,
            missing_values=val("NumberOfMissingValues"),
            metadata={
                "format": val("format"), "status": val("status"), "version": val("version"),
                "number_of_classes": classes,
                "number_of_numeric_features": _int(quality.get("NumberOfNumericFeatures")),
                "number_of_symbolic_features": _int(quality.get("NumberOfSymbolicFeatures")),
                "number_of_instances_with_missing_values": _int(quality.get("NumberOfInstancesWithMissingValues")),
                "qualities": quality,
            }
        )
    results = await asyncio.gather(*(normalize(row, index) for index, row in enumerate(rows[:limit])))
    return [x for x in results if x is not None]

def _int(value):
    try: return int(float(value)) if value not in (None, "") else None
    except (TypeError, ValueError): return None
