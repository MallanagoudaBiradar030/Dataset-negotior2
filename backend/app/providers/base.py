import logging
import httpx
from dotenv import load_dotenv
import os
from app.models.schemas import DatasetRecord

load_dotenv()
TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "12"))
logger = logging.getLogger("dataset_negotiator.providers")

class ProviderError(Exception): pass

def log_dataset_metadata(provider: str, raw_metadata: dict, record: DatasetRecord) -> None:
    if os.getenv("APP_ENV", "production").lower() != "development":
        return
    extracted = {
        "instances": record.instances,
        "features_count": record.features_count,
        "features": record.features,
        "target": record.target,
        "license": record.license,
        "description": record.description,
        "task": record.task,
        "missing_values": record.missing_values,
    }
    logger.info(
        "dataset_metadata provider=%s dataset_id=%s raw=%s extracted=%s normalized=%s",
        provider,
        record.id,
        raw_metadata,
        extracted,
        record.model_dump(mode="json"),
    )

async def get_json(url: str, params=None, headers=None):
    last = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True, headers=headers) as client:
                response = await client.get(url, params=params)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            last = exc
            logger.warning("GET %s failed (attempt %s): %s", url, attempt + 1, exc)
            if exc.response.status_code not in {408, 429, 500, 502, 503, 504}:
                break
        except (httpx.HTTPError, ValueError) as exc:
            last = exc
            logger.warning("GET %s failed (attempt %s): %s", url, attempt + 1, exc)
    raise ProviderError(str(last))
