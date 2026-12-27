import re
from app.models.schemas import DatasetRecord

def clean_text(value):
    if value is None: return None
    text = re.sub(r"\\s+", " ", str(value)).strip()
    return text or None

def normalize_id(provider: str, value) -> str:
    return f"{provider}:{value}"

def deduplicate(records: list[DatasetRecord]) -> list[DatasetRecord]:
    seen = {}
    output = []
    for item in records:
        key = (item.provider.lower(), (item.url or "").rstrip("/").lower())
        fallback = (item.provider.lower(), item.name.lower().strip())
        identity = key if key[1] else fallback
        existing = seen.get(identity)
        if existing is None:
            seen[identity] = item
            output.append(item)
            continue
        _merge_record(existing, item)
    return output


def _merge_record(existing: DatasetRecord, incoming: DatasetRecord) -> None:
    for field in (
        "url",
        "description",
        "license",
        "instances",
        "features_count",
        "target",
        "task",
        "missing_values",
    ):
        current = getattr(existing, field)
        value = getattr(incoming, field)
        if _is_missing(current) and not _is_missing(value):
            setattr(existing, field, value)
    if len(incoming.features) > len(existing.features):
        existing.features = incoming.features
    _merge_metadata(existing.metadata, incoming.metadata)


def _merge_metadata(target: dict, source: dict) -> None:
    for key, value in source.items():
        current = target.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            _merge_metadata(current, value)
        elif _is_missing(current) and not _is_missing(value):
            target[key] = value
        elif isinstance(current, (list, tuple)) and isinstance(value, (list, tuple)):
            if len(value) > len(current):
                target[key] = value


def _is_missing(value) -> bool:
    return value is None or value == "" or value == [] or value == {}
