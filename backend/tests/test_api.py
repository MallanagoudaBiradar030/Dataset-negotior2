from fastapi.testclient import TestClient
from app.main import app
client=TestClient(app)
def test_health():
    r=client.get("/api/health")
    assert r.status_code==200 and "uci" in r.json()["providers"]
def test_invalid_search():
    r=client.post("/api/datasets/search",json={"query":"x"})
    assert r.status_code==422
