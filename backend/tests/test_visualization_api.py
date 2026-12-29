import sys
from pathlib import Path

from fastapi.testclient import TestClient

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from backend.main import app


def test_generate_mindmap_success():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/visualization/mindmap",
            json={"content": "人工智能学习路径：基础、模型、工程、部署"},
        )
    assert response.status_code == 200
    payload = response.json()
    assert "markdown" in payload
    assert isinstance(payload["markdown"], str)
    assert payload["markdown"].strip()


def test_generate_mindmap_empty_content_rejected():
    with TestClient(app) as client:
        response = client.post("/api/v1/visualization/mindmap", json={"content": ""})
    assert response.status_code == 422


def test_mindmap_page_served():
    with TestClient(app) as client:
        response = client.get("/api/v1/visualization/mindmap/page")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
