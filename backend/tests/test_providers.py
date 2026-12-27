import pytest
from app.providers import huggingface, openml, uci
from app.providers.base import ProviderError

@pytest.mark.asyncio
async def test_huggingface_normalizes_metadata(monkeypatch):
    async def fake(url, params=None, **kwargs):
        if url == huggingface.BASE:
            return [{"id":"sample/iris","tags":["license:mit","task_categories:tabular-classification"],"cardData":{"description":"Flower data","features":[{"name":"sepal_length"}]}}]
        if url.endswith("/size"):
            return {"size":{"dataset":{"num_rows":150,"num_columns":5}}}
        if url.endswith("/splits"):
            return {"splits":[{"config":"default","split":"train"}]}
        if url.endswith("/first-rows"):
            return {"features":[{"name":"sepal_length"},{"name":"species"}]}
        return {}
    monkeypatch.setattr(huggingface,"get_json",fake)
    rows=await huggingface.search("iris",10)
    assert rows[0].name=="sample/iris"
    assert rows[0].license=="mit"
    assert rows[0].instances==150 and rows[0].features_count==5
    assert rows[0].features==["sepal_length","species"]

@pytest.mark.asyncio
async def test_openml_normalizes_metadata(monkeypatch):
    async def fake(*args, **kwargs):
        return {"data":{"dataset":[{"did":"61","name":"iris","NumberOfInstances":"150","NumberOfFeatures":"5","default_target_attribute":"class"}]}}
    monkeypatch.setattr(openml,"get_json",fake)
    rows=await openml.search("iris",10)
    assert rows[0].instances==150 and rows[0].target=="class"

@pytest.mark.asyncio
async def test_uci_normalizes_metadata(monkeypatch):
    async def fake(url, params=None, **kwargs):
        if url.endswith("/list"):
            return {"status":200,"data":[{"id":53,"name":"Iris"}]}
        return {"status":200,"data":{"uci_id":53,"name":"Iris","num_instances":150,"num_features":4,"license":"CC BY 4.0","variables":[{"name":"sepal_length","role":"Feature"},{"name":"species","role":"Target"}]}}
    monkeypatch.setattr(uci,"get_json",fake)
    rows=await uci.search("iris",10)
    assert rows[0].name=="Iris" and rows[0].features_count==4
    assert rows[0].target=="species" and rows[0].features==["sepal_length"]

@pytest.mark.asyncio
async def test_empty_provider_responses(monkeypatch):
    async def empty(*args, **kwargs): return {"data":[]}
    monkeypatch.setattr(uci,"get_json",empty)
    assert await uci.search("nothing")==[]

@pytest.mark.asyncio
async def test_provider_error_is_propagated(monkeypatch):
    async def fail(*args, **kwargs): raise ProviderError("offline")
    monkeypatch.setattr(huggingface,"get_json",fail)
    with pytest.raises(ProviderError): await huggingface.search("iris")
