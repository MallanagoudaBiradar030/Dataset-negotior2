from app.providers.base import get_json
from app.models.schemas import DatasetRecord

BASE = "https://huggingface.co/api/datasets"

async def search(query: str, limit: int = 30) -> list[DatasetRecord]:
    data = await get_json(BASE, {"search": query, "limit": limit, "full": "true"})
    records = []
    for row in data if isinstance(data, list) else []:
        ident = row.get("id")
        if not ident: continue
        tags = row.get("tags") or []
        records.append(DatasetRecord(
            id=f"huggingface:{ident}", provider="Hugging Face", name=ident,
            description=row.get("description") or row.get("cardData", {}).get("description"),
            url=f"https://huggingface.co/datasets/{ident}",
            license=row.get("cardData", {}).get("license") or next((t.split(":",1)[1] for t in tags if t.startswith("license:")), None),
            features=[f.get("name") for f in (row.get("cardData", {}).get("features") or []) if isinstance(f, dict) and f.get("name")],
            task=", ".join(t for t in tags if any(x in t.lower() for x in ["task_categories:", "task_ids:"])) or None,
            metadata={"tags": tags, "downloads": row.get("downloads"), "likes": row.get("likes")}
        ))
    return records
