import pytest

from app.models.schemas import DatasetRecord
from app.providers.base import ProviderError
from app.services.dataset_search import PROVIDERS, run_search
from app.services.task_understanding import understand
from app.services.recommendation import rank

def test_understand_diabetes():
    a=understand("predict diabetes using machine learning")
    assert a.domain=="diabetes"
    assert a.task_type in {"classification","regression"}

def test_rank_and_score():
    a=understand("iris flower classification")
    good=DatasetRecord(id="uci:53",provider="UCI",name="Iris",description="Iris plant species classification",url="https://archive.ics.uci.edu/dataset/53/iris")
    weak=DatasetRecord(id="openml:2",provider="OpenML",name="Credit data",description="bank credit")
    result=rank([weak,good],a)
    assert result[0].name=="Iris"
    assert result[0].compatibility_score > result[1].compatibility_score
    assert len(set(result[0].scores.values())) > 1
    assert 0 <= result[0].compatibility_score <= 100
    assert set(result[0].scores)=={"task_relevance","semantic_similarity","feature_compatibility","domain_relevance","metadata_completeness"}

def test_deduplication():
    a=understand("iris")
    x=DatasetRecord(id="uci:1",provider="UCI",name="Iris",url="https://example.org/iris")
    y=DatasetRecord(
        id="uci:2",
        provider="UCI",
        name="Iris copy",
        url="https://example.org/iris",
        description="Original repository description",
        instances=150,
        features_count=4,
        features=["sepal length"],
        metadata={"source": {"variables": [{"name": "sepal length"}]}},
    )
    result=rank([x,y],a)
    assert len(result)==1
    assert result[0].description=="Original repository description"
    assert result[0].instances==150 and result[0].features_count==4
    assert result[0].features==["sepal length"]
    assert result[0].metadata["source"]["variables"][0]["name"]=="sepal length"

@pytest.mark.asyncio
async def test_provider_failure_does_not_block_other_providers(monkeypatch):
    async def failing_provider(query, limit):
        raise ProviderError("offline")

    async def openml_provider(query, limit):
        return [DatasetRecord(
            id="openml:61",
            provider="OpenML",
            name="Iris",
            description="Iris classification dataset",
            task="classification",
            instances=150,
            features_count=5,
        )]

    async def empty_uci_provider(query, limit):
        return []

    monkeypatch.setitem(PROVIDERS, "huggingface", failing_provider)
    monkeypatch.setitem(PROVIDERS, "openml", openml_provider)
    monkeypatch.setitem(PROVIDERS, "uci", empty_uci_provider)
    _, results, statuses = await run_search(
        "iris flower classification",
        ["huggingface", "openml", "uci"],
        10,
    )

    assert statuses["huggingface"]["status"] == "error"
    assert statuses["openml"]["status"] == "ok"
    assert [dataset.id for dataset in results] == ["openml:61"]


@pytest.mark.asyncio
async def test_search_merges_metadata_from_duplicate_expanded_queries(monkeypatch):
    calls = 0

    async def openml_provider(query, limit):
        nonlocal calls
        calls += 1
        return [DatasetRecord(
            id="openml:61",
            provider="OpenML",
            name="iris",
            description="Iris metadata" if calls > 1 else None,
            instances=150 if calls > 1 else None,
            features_count=5 if calls > 1 else None,
            features=["sepal", "class"] if calls > 1 else [],
            metadata={"quality_metrics": {"NumberOfInstances": "150"} if calls > 1 else {}},
        )]

    monkeypatch.setitem(PROVIDERS, "openml", openml_provider)
    _, results, _ = await run_search("iris flower classification", ["openml"], 10)

    assert len(results) == 1
    assert results[0].description == "Iris metadata"
    assert results[0].instances == 150
    assert results[0].features == ["sepal", "class"]
    assert results[0].metadata["quality_metrics"]["NumberOfInstances"] == "150"
