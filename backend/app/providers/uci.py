import asyncio
from app.providers.base import get_json
from app.models.schemas import DatasetRecord

LIST_URL = "https://archive.ics.uci.edu/api/datasets/list"
DETAIL_URL = "https://archive.ics.uci.edu/api/dataset"

async def search(query: str, limit: int = 30) -> list[DatasetRecord]:
    # UCI's supported catalogue list endpoint searches names; detail endpoint
    # provides the authoritative metadata and variable definitions.
    listing = await get_json(LIST_URL, {"search": query, "filter": "python"})
    rows = listing.get("data", []) if isinstance(listing, dict) and listing.get("status", 200) == 200 else []
    if isinstance(rows, dict): rows = [rows]
    rows = [row for row in rows if row.get("id") is not None][:limit]

    async def detail(row):
        did = row.get("id")
        try:
            payload = await get_json(DETAIL_URL, {"id": did})
            meta = payload.get("data", {}) if isinstance(payload, dict) else {}
            if not meta or payload.get("status", 200) != 200: meta = row
        except Exception:
            # Keep catalogue result if the optional detail request fails.
            meta = row
        variables = meta.get("variables") or []
        if isinstance(variables, dict): variables = [variables]
        feature_names = [v.get("name") for v in variables if isinstance(v, dict) and v.get("role") == "Feature" and v.get("name")]
        targets = [v.get("name") for v in variables if isinstance(v, dict) and v.get("role") == "Target" and v.get("name")]
        target = meta.get("target_col") or (", ".join(targets) if targets else None)
        repo_url = meta.get("repository_url") or f"https://archive.ics.uci.edu/dataset/{did}"
        task = meta.get("task")
        if isinstance(task, list): task = ", ".join(str(x) for x in task)
        return DatasetRecord(
            id=f"uci:{did}", provider="UCI", name=str(meta.get("name") or row.get("name") or f"Dataset {did}"),
            description=meta.get("abstract") or meta.get("description") or row.get("description"),
            url=repo_url, instances=_int(meta.get("num_instances")), features_count=_int(meta.get("num_features")),
            features=feature_names, target=target, task=task,
            missing_values=str(meta.get("has_missing_values")) if meta.get("has_missing_values") is not None else None,
            license=meta.get("license"),
            metadata={k: meta.get(k) for k in ["area", "characteristics", "feature_types", "dataset_doi", "year_of_dataset_creation"] if meta.get(k) is not None}
        )
    return await asyncio.gather(*(detail(row) for row in rows))

def _int(value):
    try: return int(value) if value not in (None, "") else None
    except (TypeError, ValueError): return None
