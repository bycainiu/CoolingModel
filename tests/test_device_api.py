from fastapi.testclient import TestClient

from apps.api.main import app


def test_list_single_devices_returns_eight(monkeypatch):
    monkeypatch.setattr("apps.api.main.predictor", object())
    monkeypatch.setattr(
        "apps.api.main.list_single_device_status",
        lambda: [{"device_code": f"D{i}"} for i in range(8)],
    )
    client = TestClient(app)
    resp = client.get("/api/devices")
    assert resp.status_code == 200
    assert len(resp.json()["devices"]) == 8
