import asyncio
from app.providers.base import get_json
from app.models.schemas import DatasetRecord

BASE = "https://huggingface.co/api/datasets"
VIEWER = "https://datasets-server.huggingface.co"

async def _viewer_metadata(dataset_id: str):
    """Read row/column counts and feature names from the official HF Dataset Viewer."""
    async def safe(path, params):
        try:
            return await get_json(f"{VIEWER}/{path}", params)
        except Exception:
            return {}
    size, splits = await asyncio.gather(
        safe("size", {"dataset": dataset_id}),
        safe("splits", {"dataset": dataset_id}),
    )
    size_data = (size.get("size") or {}).get("dataset") or {}
    configs = (size.get("size") or {}).get("configs") or []
    # Dataset-level counts are preferred; a config count is a fallback only when one exists.
    num_rows = _int(size_data.get("num_rows"))
    num_columns = _int(size_data.get("num_columns"))
    if num_columns is None and configs:
        num_columns = _int(configs[0].get("num_columns"))
    split_rows = (splits.get("splits") or [])
    feature_names = []
    target = None
    if split_rows:
        first = split_rows[0]
        preview = await safe("first-rows", {
            "dataset": dataset_id,
            "config": first.get("config", "default"),
            "split": first.get("split", "train"),
        })
        for feature in preview.get("features") or []:
            name = feature.get("name")
            if name and name not in feature_names:
                feature_names.append(name)
        if num_columns is None and feature_names:
            num_columns = len(feature_names)
    return num_rows, num_columns, feature_names, target, {
        "viewer_splits": [{"config": x.get("config"), "split": x.get("split")} for x in split_rows],
        "viewer_available": bool(split_rows),
    }

async def search(query: str, limit: int = 30) -> list[DatasetRecord]:
    data = await get_json(BASE, {"search": query, "limit": limit, "full": "true"})
    rows = data if isinstance(data, list) else []
    async def normalize(row, index):
        ident = row.get("id")
        if not ident:
            return None
        tags = row.get("tags") or []
        card = row.get("cardData") or {}
        viewer = await _viewer_metadata(ident) if index < 8 else (None, None, [], None, {})
        instances, feature_count, feature_names, viewer_target, viewer_meta = viewer
        features = feature_names or [f.get("name") for f in (card.get("features") or []) if isinstance(f, dict) and f.get("name")]
        return DatasetRecord(
            id=f"huggingface:{ident}", provider="Hugging Face", name=ident,
            description=card.get("description") or row.get("description"),
            url=f"https://huggingface.co/datasets/{ident}",
            license=card.get("license") or next((t.split(":",1)[1] for t in tags if t.startswith("license:")), None),
            instances=instances,
            features_count=feature_count if feature_count is not None else (len(features) if features else None),
            features=features,
            target=card.get("target") or card.get("target_column") or viewer_target,
            task=", ".join(t.split(":",1)[1] for t in tags if t.startswith(("task_categories:", "task_ids:"))) or None,
            metadata={"tags": tags, "downloads": row.get("downloads"), "likes": row.get("likes"), **viewer_meta}
        )
    normalized = await asyncio.gather(*(normalize(row, index) for index, row in enumerate(rows[:limit])))
    return [item for item in normalized if item is not None]

def _int(value):
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None
