import asyncio
import logging
from app.models.schemas import DatasetRecord, TaskAnalysis
from app.services.task_understanding import understand
from app.services.recommendation import rank
from app.providers import huggingface, openml, uci

logger=logging.getLogger("dataset_negotiator.search")
PROVIDERS={"huggingface":huggingface.search,"openml":openml.search,"uci":uci.search}
CACHE: dict[str,DatasetRecord]={}

async def run_search(query: str, selected: list[str], limit: int):
    analysis=understand(query)
    async def provider_call(name, fn):
        # Multiple expanded searches improve recall; provider errors are isolated.
        queries=analysis.expanded_queries[:3]
        query_semaphore=asyncio.Semaphore(2)

        async def search_query(search_text):
            async with query_semaphore:
                return await fn(search_text,max(5,limit//2))

        batches=await asyncio.gather(
            *(search_query(q) for q in queries),
            return_exceptions=True,
        )
        merged=[]
        errors=[]
        for query_result, result in zip(queries,batches):
            if isinstance(result,Exception):
                logger.warning("%s search failed for %r: %s",name,query_result,result)
                errors.append(str(result))
            else:
                merged.extend(result)
        status="partial" if errors and merged else ("error" if errors else "ok")
        return name,merged,{"status":status,"count":len(merged),"errors":errors}
    calls=[provider_call(name,PROVIDERS[name]) for name in selected if name in PROVIDERS]
    outcomes=await asyncio.gather(*calls)
    records=[]
    statuses={name:{"status":"not_selected","count":0,"errors":[]} for name in PROVIDERS}
    for name,items,status in outcomes:
        records.extend(items); statuses[name]=status
    results=rank(_merge_records(records),analysis)[:limit]
    CACHE.clear()
    CACHE.update({x.id:x for x in results})
    return analysis,results,statuses


def _merge_records(records: list[DatasetRecord]) -> list[DatasetRecord]:
    merged: dict[str, DatasetRecord] = {}
    for record in records:
        existing = merged.get(record.id)
        if existing is None:
            merged[record.id] = record
            continue

        for field in (
            "description",
            "url",
            "license",
            "instances",
            "features_count",
            "target",
            "task",
            "missing_values",
        ):
            current = getattr(existing, field)
            incoming = getattr(record, field)
            if _is_missing(current) and not _is_missing(incoming):
                setattr(existing, field, incoming)
        if len(record.features) > len(existing.features):
            existing.features = record.features
        _merge_metadata(existing.metadata, record.metadata)
    return list(merged.values())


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
