import os
from fastapi import APIRouter, HTTPException
from app.models.schemas import SearchRequest, SearchResponse, TaskAnalysis, CompareRequest
from app.services.task_understanding import understand
from app.services.dataset_search import run_search, CACHE
from app.services.comparison import compare

router=APIRouter(prefix="/api")
@router.get("/health")
async def health():
    return {"status":"ok","providers":["huggingface","openml","uci"]}
@router.post("/task/understand",response_model=TaskAnalysis)
async def understand_task(body: SearchRequest):
    return understand(body.query)
@router.post("/datasets/search",response_model=SearchResponse)
async def search_datasets(body: SearchRequest):
    analysis,results,statuses=await run_search(body.query,body.providers,body.limit)
    return SearchResponse(analysis=analysis,results=results,providers=statuses,total=len(results))
@router.post("/datasets/recommend",response_model=SearchResponse)
async def recommend_datasets(body: SearchRequest):
    return await search_datasets(body)
@router.post("/datasets/compare")
async def compare_datasets(body: CompareRequest):
    items=body.datasets or [CACHE[x] for x in body.dataset_ids if x in CACHE]
    if len(items)<2: raise HTTPException(404,"Provide at least two datasets from the latest search or include dataset objects.")
    return compare(items)
@router.get("/datasets/{dataset_id:path}")
async def dataset_detail(dataset_id: str):
    item=CACHE.get(dataset_id)
    if not item: raise HTTPException(404,"Dataset not found in the latest search. Search again first.")
    return item

async def debug_dataset_metadata(dataset_id: str):
    if os.getenv("APP_ENV","production").lower() != "development":
        raise HTTPException(404,"Not found")
    item=CACHE.get(dataset_id)
    if not item: raise HTTPException(404,"Dataset not found in the latest search. Search again first.")
    return {
        "dataset_id":dataset_id,
        "raw_metadata":item.metadata,
        "normalized":item.model_dump(mode="json"),
    }

if os.getenv("APP_ENV","production").lower() == "development":
    router.add_api_route(
        "/debug/datasets/{dataset_id:path}",
        debug_dataset_metadata,
        methods=["GET"],
        include_in_schema=False,
    )
