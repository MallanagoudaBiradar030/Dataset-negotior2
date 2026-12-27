import re
from app.models.schemas import DatasetRecord

def clean_text(value):
    if value is None: return None
    text = re.sub(r"\\s+", " ", str(value)).strip()
    return text or None

def normalize_id(provider: str, value) -> str:
    return f"{provider}:{value}"

def deduplicate(records: list[DatasetRecord]) -> list[DatasetRecord]:
    seen, output = set(), []
    for item in records:
        key = (item.provider.lower(), (item.url or "").rstrip("/").lower())
        fallback = (item.provider.lower(), item.name.lower().strip())
        identity = key if key[1] else fallback
        if identity in seen: continue
        seen.add(identity); output.append(item)
    return output
