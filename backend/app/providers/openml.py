import asyncio
import logging
import re
from urllib.parse import quote

from app.models.schemas import DatasetRecord
from app.providers.base import ProviderError, get_json, log_dataset_metadata

BASE = "https://www.openml.org/api/v1/json/data"
MAX_METADATA_CONCURRENCY = 4
HEADERS = {"Accept": "application/json", "User-Agent": "AI-Dataset-Negotiator/1.0"}

logger = logging.getLogger("dataset_negotiator.providers.openml")


async def search(query: str, limit: int = 30) -> list[DatasetRecord]:
    data = None
    search_terms = [query]
    original_error = None
    successful_request = False
    for term in search_terms + _fallback_terms(query):
        url = f"{BASE}/list/data_name/{quote(term, safe='')}/limit/{limit}"
        try:
            data = await get_json(url, headers=HEADERS)
        except ProviderError as exc:
            original_error = original_error or exc
            logger.warning("OpenML list search failed for %r: %s", term, exc)
            continue
        successful_request = True
        root = data.get("data", {}) if isinstance(data, dict) else {}
        rows = root.get("dataset", []) if isinstance(root, dict) else []
        if rows:
            break
    else:
        if original_error and not successful_request:
            raise original_error
        return []

    root = data.get("data", {}) if isinstance(data, dict) else {}
    rows = root.get("dataset", []) if isinstance(root, dict) else []
    if isinstance(rows, dict):
        rows = [rows]

    valid_rows = [row for row in rows if isinstance(row, dict) and row.get("did") is not None]
    records = [_record(row) for row in valid_rows]
    semaphore = asyncio.Semaphore(MAX_METADATA_CONCURRENCY)
    await asyncio.gather(
        *(
            _enrich(record, row, semaphore)
            for record, row in zip(records, valid_rows)
        )
    )
    for record in records:
        log_dataset_metadata("openml", record.metadata, record)
    return records


def _fallback_terms(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9_]+", query.lower())
    fallbacks = []
    if "house" in words or "home" in words:
        fallbacks.append("housing")
    fallbacks.extend(word for word in words if len(word) >= 4 and word not in {"predict", "prediction"})
    return list(dict.fromkeys(term for term in fallbacks if term != query.lower()))


def _record(row: dict) -> DatasetRecord:
    qualities = _quality_map(row.get("quality"))
    number_of_classes = _int(_quality_value(qualities, "NumberOfClasses"))
    target = _text(row.get("default_target_attribute"))
    if target and number_of_classes is not None and number_of_classes > 0:
        task = "classification"
    elif target and number_of_classes == 0:
        task = "regression"
    else:
        task = None

    missing_count = _int(_quality_value(qualities, "NumberOfMissingValues"))
    instances_with_missing = _int(
        _quality_value(qualities, "NumberOfInstancesWithMissingValues")
    )
    features_count = _int(_quality_value(qualities, "NumberOfFeatures"))
    instances = _int(_quality_value(qualities, "NumberOfInstances"))
    if instances is None:
        instances = _int(row.get("NumberOfInstances"))
    if features_count is None:
        features_count = _int(row.get("NumberOfFeatures"))

    return DatasetRecord(
        id=f"openml:{row['did']}",
        provider="OpenML",
        name=_text(row.get("name")) or f"Dataset {row['did']}",
        description=_text(row.get("description")),
        url=f"https://www.openml.org/d/{row['did']}",
        license=_text(row.get("licence") or row.get("license")),
        instances=instances,
        features_count=features_count,
        target=target,
        task=task,
        missing_values=_missing_values(missing_count, instances_with_missing),
        metadata={
            "number_of_classes": number_of_classes,
            "numeric_feature_count": _int(_quality_value(qualities, "NumberOfNumericFeatures")),
            "categorical_feature_count": _int(_quality_value(qualities, "NumberOfSymbolicFeatures")),
            "quality_metrics": qualities,
            "openml_listing": row,
            "format": row.get("format"),
            "status": row.get("status"),
            "visibility": row.get("visibility"),
            "version": row.get("version"),
        },
    )


async def _enrich(record: DatasetRecord, row: dict, semaphore: asyncio.Semaphore) -> None:
    did = row["did"]
    detail, qualities, feature_data = await asyncio.gather(
        _optional_json(f"{BASE}/{did}", semaphore),
        _optional_json(f"{BASE}/qualities/{did}", semaphore),
        _optional_json(f"{BASE}/features/{did}", semaphore),
    )

    description = _nested(detail, "data_set_description")
    if isinstance(description, dict):
        record.description = _text(description.get("description")) or record.description
        record.name = _text(description.get("name")) or record.name
        record.target = _text(description.get("default_target_attribute")) or record.target
        record.license = _text(description.get("licence") or description.get("license")) or record.license
        record.url = f"https://www.openml.org/d/{did}"
        record.metadata["openml_description"] = description

    quality_root = _nested(qualities, "data_qualities")
    quality_map = _quality_map(quality_root.get("quality") if isinstance(quality_root, dict) else None)
    if quality_map:
        record.metadata["quality_metrics"] = quality_map
        _apply_quality(record, quality_map)

    feature_root = _nested(feature_data, "data_features")
    feature_rows = feature_root.get("feature", []) if isinstance(feature_root, dict) else []
    if isinstance(feature_rows, dict):
        feature_rows = [feature_rows]
    if isinstance(feature_rows, list):
        _apply_features(record, feature_rows)
        record.metadata["feature_metadata"] = feature_rows


async def _optional_json(url: str, semaphore: asyncio.Semaphore):
    try:
        async with semaphore:
            return await get_json(url, headers=HEADERS)
    except ProviderError as exc:
        logger.warning("Optional OpenML metadata request failed for %s: %s", url, exc)
        return None


def _apply_quality(record: DatasetRecord, qualities: dict) -> None:
    for key, field in (
        ("NumberOfInstances", "instances"),
        ("NumberOfFeatures", "features_count"),
    ):
        value = _int(_quality_value(qualities, key))
        if value is not None:
            setattr(record, field, value)

    classes = _int(_quality_value(qualities, "NumberOfClasses"))
    if classes is not None:
        record.metadata["number_of_classes"] = classes
        if record.target:
            record.task = "classification" if classes > 0 else "regression"

    numeric_count = _int(_quality_value(qualities, "NumberOfNumericFeatures"))
    if numeric_count is not None:
        record.metadata["numeric_feature_count"] = numeric_count
    categorical_count = _int(_quality_value(qualities, "NumberOfSymbolicFeatures"))
    if categorical_count is not None:
        record.metadata["categorical_feature_count"] = categorical_count
    missing_values = _missing_values(
        _int(_quality_value(qualities, "NumberOfMissingValues")),
        _int(_quality_value(qualities, "NumberOfInstancesWithMissingValues")),
    )
    if missing_values is not None:
        record.missing_values = missing_values


def _apply_features(record: DatasetRecord, feature_rows: list[dict]) -> None:
    unique_names = []
    seen = set()
    numeric = []
    categorical = []
    targets = []

    for feature in feature_rows:
        if not isinstance(feature, dict):
            continue
        name = _text(feature.get("name"))
        if not name:
            continue
        normalized = name.casefold()
        if normalized not in seen:
            unique_names.append(name)
            seen.add(normalized)
        kind = str(feature.get("data_type") or "").lower()
        if kind in {"numeric", "integer", "real", "float"}:
            numeric.append(name)
        elif kind in {"nominal", "categorical", "string", "boolean"}:
            categorical.append(name)
        if _truthy(feature.get("is_target")):
            targets.append(name)

    if unique_names:
        record.features = unique_names
    if not record.target and targets:
        record.target = ", ".join(dict.fromkeys(targets))
    if numeric:
        record.metadata["numeric_features"] = list(dict.fromkeys(numeric))
    if categorical:
        record.metadata["categorical_features"] = list(dict.fromkeys(categorical))


def _quality_map(value) -> dict:
    rows = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
    return {
        row["name"]: row.get("value")
        for row in rows
        if isinstance(row, dict) and row.get("name") and row.get("value") not in (None, [])
    }


def _quality_value(qualities: dict, key: str):
    return qualities.get(key)


def _missing_values(count, instance_count):
    if count is None and instance_count is None:
        return None
    if count is not None and instance_count is not None:
        return f"{count} missing values; {instance_count} instances contain missing values"
    if count is not None:
        return f"{count} missing values"
    return f"{instance_count} instances with missing values"


def _nested(payload, key):
    return payload.get(key) if isinstance(payload, dict) else None


def _int(value):
    try:
        number = float(value)
        return int(number) if number.is_integer() else None
    except (TypeError, ValueError, OverflowError):
        return None


def _text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def _truthy(value):
    return value is True or str(value).lower() in {"true", "1", "yes"}
