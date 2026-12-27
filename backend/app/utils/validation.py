from urllib.parse import urlparse

def valid_http_url(value: str | None) -> bool:
    if not value: return False
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
