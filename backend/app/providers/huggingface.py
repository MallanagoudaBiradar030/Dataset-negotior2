import asyncio
import logging
from urllib.parse import quote

from app.models.schemas import DatasetRecord
from app.providers.base import ProviderError, get_json, log_dataset_metadata

BASE = "https://huggingface.co/api/datasets"
VIEWER_BASE = "https://datasets-server.huggingface.co"
MAX_METADATA_CONCURRENCY = 3

logger = logging.getLogger("dataset_negotiator.providers.huggingface")


async def search(query: str, limit: int = 30) -> list[DatasetRecord]:
    data = await get_json(BASE, {"search": query, "limit": limit, "full": "true"})
    rows = data if isinstance(data, list) else data.get("datasets", []) if isinstance(data, dict) else []
    valid_rows = [row for row in rows if isinstance(row, dict) and row.get("id")]
    records = [_record(row) for row in valid_rows]

    semaphore = asyncio.Semaphore(MAX_METADATA_CONCURRENCY)
    await asyncio.gather(
        *(
            _enrich(record, row, semaphore)
            for record, row in zip(records, valid_rows)
        )
    )
    for record in records:
        log_dataset_metadata("huggingface", record.metadata, record)
    return records


def _record(row: dict) -> DatasetRecord:
    card = row.get("cardData") if isinstance(row.get("cardData"), dict) else {}
    tags = _as_list(row.get("tags"))
    card_features = _feature_names(card.get("features"))
    license_name = card.get("license") or _tag_value(tags, "license:")
    task_tags = [
        tag.split(":", 1)[1]
        for tag in tags
        if isinstance(tag, str) and tag.lower().startswith(("task_categories:", "task_ids:"))
    ]
    task = ", ".join(dict.fromkeys(task_tags)) or row.get("pipeline_tag")
    description = row.get("description") or card.get("description")
    instances = _int(row.get("num_rows"))
    if instances is None:
        instances = _int(card.get("num_rows"))
    features_count = _int(row.get("features_count"))
    if features_count is None and card_features:
        features_count = len(card_features)

    return DatasetRecord(
        id=f"huggingface:{row['id']}",
        provider="Hugging Face",
        name=str(row["id"]),
        description=_text(description),
        url=f"https://huggingface.co/datasets/{row['id']}",
        license=_text(license_name),
        instances=instances,
        features_count=features_count,
        features=card_features,
        task=_text(task),
        metadata={
            "tags": tags,
            "downloads": row.get("downloads"),
            "likes": row.get("likes"),
            "huggingface_api": row,
        },
    )


async def _enrich(record: DatasetRecord, row: dict, semaphore: asyncio.Semaphore) -> None:
    dataset_id = row["id"]
    size, split_info = await asyncio.gather(
        _optional_json(f"{VIEWER_BASE}/size", {"dataset": dataset_id}, semaphore),
        _optional_json(f"{VIEWER_BASE}/splits", {"dataset": dataset_id}, semaphore),
    )

    size_data = size.get("size", {}) if isinstance(size, dict) else {}
    if not isinstance(size_data, dict):
        size_data = {}
    size_splits = _as_list(size_data.get("splits"))
    size_configs = _as_list(size_data.get("configs"))
    available_splits = _as_list(split_info.get("splits")) if isinstance(split_info, dict) else []
    all_splits = _unique_splits(size_splits + available_splits)
    config_name, split_name, instances, columns = _select_view(size_configs, size_splits, all_splits)

    first_rows = None
    if config_name and split_name:
        first_rows = await _optional_json(
            f"{VIEWER_BASE}/first-rows",
            {"dataset": dataset_id, "config": config_name, "split": split_name},
            semaphore,
        )

    viewer_features = _feature_names(first_rows.get("features")) if isinstance(first_rows, dict) else []
    if viewer_features:
        record.features = viewer_features
    if instances is not None:
        record.instances = instances
    if columns is not None:
        record.features_count = columns
    elif record.features and record.features_count is None:
        record.features_count = len(record.features)

    if any((
        record.description is None,
        record.license is None,
        record.task is None,
        record.instances is None,
        record.features_count is None,
        not record.features,
    )):
        detail = await _optional_json(
            f"{BASE}/{quote(dataset_id, safe='/')}",
            None,
            semaphore,
        )
        if isinstance(detail, dict):
            _apply_hub_detail(record, detail)

    viewer_metadata = {
        "configurations": size_configs,
        "splits": all_splits,
        "selected_config": config_name,
        "selected_split": split_name,
        "features": first_rows.get("features") if isinstance(first_rows, dict) else None,
    }
    record.metadata["dataset_viewer"] = viewer_metadata


def _apply_hub_detail(record: DatasetRecord, detail: dict) -> None:
    card = detail.get("cardData") if isinstance(detail.get("cardData"), dict) else {}
    tags = _as_list(detail.get("tags"))
    description = _text(detail.get("description")) or _text(card.get("description"))
    if description and (not record.description or len(description) > len(record.description)):
        record.description = description

    license_name = _text(card.get("license")) or _tag_value(tags, "license:")
    if not record.license and license_name:
        record.license = license_name

    if record.instances is None:
        record.instances = _int(detail.get("num_rows"))
        if record.instances is None:
            record.instances = _int(card.get("num_rows"))

    detail_features = _feature_names(card.get("features"))
    if len(detail_features) > len(record.features):
        record.features = detail_features
    feature_count = _int(detail.get("features_count"))
    if record.features_count is None:
        record.features_count = feature_count
        if record.features_count is None and record.features:
            record.features_count = len(record.features)

    task_tags = [
        tag.split(":", 1)[1]
        for tag in tags
        if isinstance(tag, str) and tag.lower().startswith(("task_categories:", "task_ids:"))
    ]
    task = ", ".join(dict.fromkeys(task_tags)) or detail.get("pipeline_tag")
    if not record.task and task:
        record.task = task
    record.metadata["huggingface_detail_api"] = detail


async def _optional_json(url: str, params: dict | None, semaphore: asyncio.Semaphore):
    try:
        async with semaphore:
            return await get_json(url, params)
    except ProviderError as exc:
        logger.warning("Optional Hugging Face metadata request failed for %s: %s", url, exc)
        return None


def _select_view(configs: list, size_splits: list, splits: list):
    rows_by_config: dict[str, int] = {}
    # Configurations are dataset variants; aggregate splits only within each variant.
    for split in size_splits:
        if not isinstance(split, dict):
            continue
        config = split.get("config")
        rows = _int(split.get("num_rows"))
        if config and rows is not None:
            rows_by_config[config] = rows_by_config.get(config, 0) + rows

    if rows_by_config:
        selected_config = max(rows_by_config, key=rows_by_config.get)
    else:
        selected_config = next(
            (item.get("config") for item in configs if isinstance(item, dict) and item.get("config")),
            None,
        )
        if selected_config is None:
            selected_config = next(
                (item.get("config") for item in splits if isinstance(item, dict) and item.get("config")),
                None,
            )

    matching = [
        item for item in size_splits
        if isinstance(item, dict) and item.get("config") == selected_config
    ]
    matching.sort(key=lambda item: _int(item.get("num_rows")) or 0, reverse=True)
    selected_split = matching[0] if matching else next(
        (
            item for item in splits
            if isinstance(item, dict) and item.get("config") == selected_config
        ),
        None,
    )
    config_row = next(
        (
            item for item in configs
            if isinstance(item, dict) and item.get("config") == selected_config
        ),
        {},
    )
    if selected_split is None:
        instances = rows_by_config.get(selected_config)
        if instances is None:
            instances = _int(config_row.get("num_rows"))
        return selected_config, None, instances, _int(config_row.get("num_columns"))

    split_name = selected_split.get("split")
    instances = rows_by_config.get(selected_config)
    if instances is None:
        instances = _int(config_row.get("num_rows"))
    columns = _int(selected_split.get("num_columns"))
    if columns is None:
        columns = next(
            (
                _int(item.get("num_columns"))
                for item in configs
                if isinstance(item, dict) and item.get("config") == selected_config
            ),
            None,
        )
    return selected_config, split_name, instances, columns


def _unique_splits(items: list) -> list[dict]:
    unique = {}
    for item in items:
        if not isinstance(item, dict) or not item.get("config") or not item.get("split"):
            continue
        unique[(item["config"], item["split"])] = item
    return list(unique.values())


def _feature_names(value) -> list[str]:
    if isinstance(value, dict):
        value = value.get("features", value.get("columns", []))
    names = []
    seen = set()
    for feature in _as_list(value):
        name = feature.get("name") if isinstance(feature, dict) else feature
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        key = name.casefold()
        if key not in seen:
            names.append(name)
            seen.add(key)
    return names


def _tag_value(tags: list, prefix: str):
    return next(
        (tag.split(":", 1)[1] for tag in tags if isinstance(tag, str) and tag.lower().startswith(prefix)),
        None,
    )


def _as_list(value) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return [value]
    return []


def _int(value):
    try:
        number = float(value)
        return int(number) if number.is_integer() else None
    except (TypeError, ValueError, OverflowError):
        return None


def _text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None
