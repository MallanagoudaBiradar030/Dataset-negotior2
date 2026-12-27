import asyncio, logging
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
        try:
            # Multiple expanded searches improve recall; provider errors are isolated.
            batches=await asyncio.gather(*(fn(q, max(5,limit//2)) for q in analysis.expanded_queries[:3]),return_exceptions=True)
            merged=[]
            errors=[]
            for result in batches:
                if isinstance(result,Exception): errors.append(str(result))
                else: merged.extend(result)
            return name,merged,{"status":"partial" if errors and merged else ("error" if errors else "ok"),"count":len(merged),"errors":errors}
        except Exception as exc:
            logger.exception("%s search failed",name)
            return name,[],{"status":"error","count":0,"errors":[str(exc)]}
    calls=[provider_call(name,PROVIDERS[name]) for name in selected if name in PROVIDERS]
    outcomes=await asyncio.gather(*calls)
    records=[]
    statuses={name:{"status":"not_selected","count":0,"errors":[]} for name in PROVIDERS}
    for name,items,status in outcomes:
        records.extend(items); statuses[name]=status
    results=rank(records,analysis)[:limit]
    CACHE.clear()
    CACHE.update({x.id:x for x in results})
    return analysis,results,statuses
