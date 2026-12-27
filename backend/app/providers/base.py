import logging
import httpx
from dotenv import load_dotenv
import os

load_dotenv()
TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "12"))
logger = logging.getLogger("dataset_negotiator.providers")

class ProviderError(Exception): pass

async def get_json(url: str, params=None, headers=None):
    last = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True, headers=headers) as client:
                response = await client.get(url, params=params)
                response.raise_for_status()
                return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            last = exc
            logger.warning("GET %s failed (attempt %s): %s", url, attempt + 1, exc)
    raise ProviderError(str(last))
