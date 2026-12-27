import asyncio
import logging

from app.models.schemas import DatasetRecord
from app.providers.base import ProviderError, get_json, log_dataset_metadata

LIST_URL = "https://archive.ics.uci.edu/api/datasets/list"
DETAIL_URL = "https://archive.ics.uci.edu/api/dataset"
MAX_DETAIL_CONCURRENCY = 4

logger = logging.getLogger("dataset_negotiator.providers.uci")


async def search(query: str, limit: int = 30) -> list[DatasetRecord]:
    listing = await get_json(LIST_URL, {"search": query, "filter": "python"})
    rows = listing.get("data", []) if isinstance(listing, dict) and listing.get("status", 200) == 200 else []
    if isinstance(rows, dict):
        rows = [rows]
    rows = [
        row for row in rows
        if isinstance(row, dict) and row.get("id") is not None
    ][:limit]

    semaphore = asyncio.Semaphore(MAX_DETAIL_CONCURRENCY)
    records = await asyncio.gather(*(_detail(row, semaphore) for row in rows))
    for row, record in zip(rows, records):
        log_dataset_metadata("uci", record.metadata, record)
    return records


async def _detail(row: dict, semaphore: asyncio.Semaphore) -> DatasetRecord:
    did = row["id"]
    try:
        async with semaphore:
            payload = await get_json(DETAIL_URL, {"id": did})
        meta = payload.get("data", {}) if isinstance(payload, dict) else {}
        if not isinstance(meta, dict) or not meta or payload.get("status", 200) != 200:
            meta = row
    except ProviderError as exc:
        logger.warning("UCI detail request failed for dataset %s: %s", did, exc)
        meta = row

    variables = _as_list(meta.get("variables"))
    feature_names = _unique_names(
        variable.get("name")
        for variable in variables
        if isinstance(variable, dict) and str(variable.get("role", "")).lower() == "feature"
    )
    targets = _unique_names(
        variable.get("name")
        for variable in variables
        if isinstance(variable, dict) and str(variable.get("role", "")).lower() == "target"
    )
    target = _text_list(meta.get("target_col")) or (", ".join(targets) if targets else None)
    additional_info = meta.get("additional_info")
    summary = additional_info.get("summary") if isinstance(additional_info, dict) else None
    description = meta.get("abstract") or meta.get("description") or row.get("description") or summary
    repo_url = meta.get("repository_url") or f"https://archive.ics.uci.edu/dataset/{did}"
    task = _text_list(meta.get("tasks") if meta.get("tasks") is not None else meta.get("task"))

    preserved_metadata = {
        key: meta[key]
        for key in ("area", "characteristics", "feature_types", "dataset_doi", "year_of_dataset_creation")
        if meta.get(key) is not None
    }
    if variables:
        preserved_metadata["variables"] = variables
    if additional_info:
        preserved_metadata["additional_info"] = additional_info
    preserved_metadata["uci_api"] = meta
    feature_count = _int(meta.get("num_features"))
    if feature_count is None and feature_names:
        feature_count = len(feature_names)

    return DatasetRecord(
        id=f"uci:{did}",
        provider="UCI",
        name=str(meta.get("name") or row.get("name") or f"Dataset {did}"),
        description=_text(description),
        url=repo_url,
        instances=_int(meta.get("num_instances")),
        features_count=feature_count,
        features=feature_names,
        target=target,
        task=task,
        missing_values=_text_list(meta.get("has_missing_values")),
        license=_text_list(meta.get("license")),
        metadata=preserved_metadata,
    )


def _unique_names(values) -> list[str]:
    names = []
    seen = set()
    for value in values:
        name = _text(value)
        if not name or name.casefold() in seen:
            continue
        names.append(name)
        seen.add(name.casefold())
    return names


def _as_list(value):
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


def _text_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        names = _unique_names(value)
        return ", ".join(names) or None
    if isinstance(value, dict):
        names = _unique_names(value.values())
        return ", ".join(names) or None
    return _text(str(value))
