"""Tests for eta_app.py. Run from the project root: pytest partA"""
import re
import uuid

import pytest
from fastapi.testclient import TestClient

import eta_app

client = TestClient(eta_app.app)
URL = "/v1/models/eta:predict"


def row(**overrides):
    base = {"distance_km": 12.5, "n_stops": 4, "hour": 14, "weekday": 2,
            "traffic_index": 0.3, "rain": 0, "weight_kg": 6.0}
    base.update(overrides)
    return base


def post(rows, **kwargs):
    return client.post(URL, json={"instances": rows}, **kwargs)


def test_valid_request():
    r = post([row()])
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"predictions", "model_version", "request_id"}
    assert body["model_version"] == eta_app.MODEL_VERSION
    assert len(body["predictions"]) == 1
    p = body["predictions"][0]
    assert isinstance(p, float) and round(p, 1) == p


def test_batch_order_preserved():
    rows = [row(distance_km=d) for d in (2.0, 80.0, 15.0, 140.0)]
    batch = post(rows).json()["predictions"]
    single = [post([r]).json()["predictions"][0] for r in rows]
    assert batch == single
    assert post(rows[::-1]).json()["predictions"] == batch[::-1]


@pytest.mark.parametrize("bad, field", [
    (row(hour=24), "instances.0.hour"),                 # out of range
    (row(distance_km="far"), "instances.0.distance_km"),  # wrong type
    ({k: v for k, v in row().items() if k != "rain"}, "instances.0.rain"),  # missing field
    (row(rain=2), "instances.0.rain"),                  # rain must be 0 or 1
    (row(weight_kg=0), "instances.0.weight_kg"),        # weight must be > 0
])
def test_invalid_input_returns_422(bad, field):
    r = post([bad])
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_failed"
    assert any(d["field"] == field for d in body["details"])
    assert all(set(d) == {"field", "msg"} for d in body["details"])


def test_wrong_top_level_key_returns_422():
    r = client.post(URL, json={"rows": [row()]})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_failed"


def test_infeasible_delivery_rejected():
    r = post([row(), row(distance_km=151, n_stops=21)])
    assert r.status_code == 422
    details = r.json()["details"]
    assert any("infeasible" in d["msg"] for d in details)
    assert any(d["field"] == "instances.1" for d in details)


def test_feasible_at_the_boundary():
    assert post([row(distance_km=150, n_stops=60)]).status_code == 200
    assert post([row(distance_km=300, n_stops=20)]).status_code == 200


@pytest.mark.parametrize("n, status", [(0, 422), (1, 200), (500, 200), (501, 422)])
def test_batch_size_limits(n, status):
    r = post([row()] * n)
    assert r.status_code == status
    if status == 200:
        assert len(r.json()["predictions"]) == n


def test_request_id_echoed():
    r = post([row()], headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    assert r.json()["request_id"] == "abc-123"


def test_request_id_generated():
    r1, r2 = post([row()]), post([row()])
    rid = r1.headers["X-Request-ID"]
    assert str(uuid.UUID(rid)) == rid
    assert r1.json()["request_id"] == rid
    assert r2.headers["X-Request-ID"] != rid


def test_request_id_on_errors():
    echoed = post([row(hour=99)], headers={"X-Request-ID": "err-7"})
    assert echoed.headers["X-Request-ID"] == "err-7" and echoed.json()["request_id"] == "err-7"
    generated = post([])
    rid = generated.headers["X-Request-ID"]
    assert uuid.UUID(rid) and generated.json()["request_id"] == rid


def test_metrics_output():
    post([row()])
    client.get("/metrics")
    text = client.get("/metrics").text
    assert re.search(r'eta_requests_total\{path="/v1/models/eta:predict",status="200"\} \d', text)
    assert 'eta_request_latency_seconds_bucket{le="+Inf"}' in text
    assert len(re.findall(r"eta_request_latency_seconds_bucket\{le=", text)) > 3
    assert "eta_request_latency_seconds_sum" in text
    assert "eta_request_latency_seconds_count" in text
    assert 'path="/metrics"' not in text


def test_metrics_count_errors():
    def count(text):
        m = re.search(r'eta_requests_total\{path="/v1/models/eta:predict",status="422"\} ([\d.]+)', text)
        return float(m.group(1)) if m else 0.0
    before = count(client.get("/metrics").text)
    post([row(hour=-1)])
    assert count(client.get("/metrics").text) == before + 1


def test_generic_500(monkeypatch):
    class Broken:
        def predict(self, X):
            raise RuntimeError("secret internal detail")
    monkeypatch.setattr(eta_app, "model", Broken())
    r = post([row()], headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    assert "secret" not in r.text and "RuntimeError" not in r.text
    assert r.json() == {"error": "internal_error", "request_id": "boom-1"}
    assert r.headers["X-Request-ID"] == "boom-1"


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}
    assert "X-Request-ID" in r.headers
