import os

os.environ["APP_ENV"]="development"

from fastapi.testclient import TestClient
from app.main import app
from app.models.schemas import DatasetRecord
from app.services.dataset_search import CACHE

client=TestClient(app)
def test_health():
    r=client.get("/api/health")
    assert r.status_code==200 and "uci" in r.json()["providers"]
def test_invalid_search():
    r=client.post("/api/datasets/search",json={"query":"x"})
    assert r.status_code==422

def test_compare_datasets():
    datasets=[
        {"id":"uci:53","provider":"UCI","name":"Iris","compatibility_score":77.48,"description":"Iris flower data","instances":150,"features_count":4,"features":["sepal length"],"target":"class","task":"Classification","missing_values":"no","url":"https://archive.ics.uci.edu/dataset/53/iris"},
        {"id":"openml:61","provider":"OpenML","name":"Iris","compatibility_score":72.5,"description":"Iris dataset","instances":150,"features_count":5,"features":["sepal_length","class"],"target":"class","task":"classification","missing_values":"0 missing values","url":"https://www.openml.org/d/61"}
    ]
    r=client.post("/api/datasets/compare",json={"dataset_ids":["uci:53","openml:61"],"datasets":datasets})
    assert r.status_code==200
    assert r.json()["fields"]==[
        "provider","name","compatibility_score","description","task","instances",
        "features_count","features","target","license","missing_values","url"
    ]
    assert len(r.json()["datasets"])==2
    assert r.json()["datasets"][0]["features"]==["sepal length"]
    assert r.json()["datasets"][0]["description"]=="Iris flower data"

def test_debug_endpoint_returns_raw_and_normalized_metadata(monkeypatch):
    dataset_id="huggingface:debug/sample"
    record=DatasetRecord(
        id=dataset_id,
        provider="Hugging Face",
        name="debug/sample",
        instances=150,
        features_count=4,
        metadata={"huggingface_api":{"id":"debug/sample","num_rows":150}},
    )
    CACHE[dataset_id]=record
    try:
        response=client.get("/api/debug/datasets/huggingface:debug/sample")
        assert response.status_code==200
        payload=response.json()
        assert payload["raw_metadata"]["huggingface_api"]["num_rows"]==150
        assert payload["normalized"]["instances"]==150
    finally:
        CACHE.pop(dataset_id,None)

    monkeypatch.setenv("APP_ENV","production")
    response=client.get("/api/debug/datasets/huggingface:debug/sample")
    assert response.status_code==404
