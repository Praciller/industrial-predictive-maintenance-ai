import json

import pytest


def _api_client():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from industrial_pm import api

    return api, TestClient(api.app)


def test_predict_is_unavailable_without_artifact(monkeypatch, tmp_path):
    api, client = _api_client()
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing.joblib")
    response = client.post(
        "/predict",
        json={
            "machine_id": "machine_01",
            "timestamp": "2025-01-01T00:00:00Z",
            "vibration": 2.0,
            "temperature": 68.0,
            "current": 14.0,
            "rpm": 1500.0,
        },
    )
    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "reason": "model artifact is not available",
    }
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model_available": False}


def test_predict_rejects_extra_and_naive_timestamp(monkeypatch, tmp_path):
    api, client = _api_client()
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing.joblib")
    body = {
        "machine_id": "machine_01",
        "timestamp": "2025-01-01T00:00:00",
        "vibration": 2.0,
        "temperature": 68.0,
        "current": 14.0,
        "rpm": 1500.0,
    }
    assert client.post("/predict", json={**body, "extra": 1}).status_code == 422
    assert client.post("/predict", json=body).status_code == 422


def test_predict_with_explicit_trusted_local_model(monkeypatch, tmp_path):
    import joblib

    from industrial_pm.data import generate_synthetic_data
    from industrial_pm.model import train_model

    api, client = _api_client()
    model, _, _ = train_model(generate_synthetic_data(hours=24 * 45))
    path = tmp_path / "trusted_synthetic_model.joblib"
    joblib.dump(model, path)
    monkeypatch.setattr(api, "MODEL_PATH", path)
    response = client.post(
        "/predict",
        json={
            "machine_id": "machine_01",
            "timestamp": "2025-01-01T00:00:00Z",
            "vibration": 2.5,
            "temperature": 69.0,
            "current": 14.2,
            "rpm": 1498.0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["machine_id"] == "machine_01"
    assert 0.0 <= body["failure_next_24h_score"] <= 1.0


def test_prediction_uses_training_window_and_rejects_unrelated_history():
    import pandas as pd

    from industrial_pm.data import LABEL, generate_synthetic_data
    from industrial_pm.features import make_features

    api, client = _api_client()
    data = generate_synthetic_data(hours=72)
    window = data.loc[data.machine_id == "machine_01"].head(6)
    expected, _ = make_features(window)
    rows = window.drop(columns=[LABEL]).to_dict("records")
    for row in rows:
        row["timestamp"] = row["timestamp"].isoformat()
    body = {**rows[-1], "history": rows[:-1]}
    actual = api.prediction_features(api.PredictionInput(**body))
    pd.testing.assert_frame_equal(actual, expected.tail(1).reset_index(drop=True))
    for invalid in (rows[-1], rows[0], {**rows[-2], "machine_id": "other"}):
        assert client.post("/predict", json={**body, "history": [invalid]}).status_code == 422


def _reading(**overrides):
    return {
        "machine_id": "machine_01",
        "timestamp": "2025-01-01T01:00:00Z",
        "vibration": 2.0,
        "temperature": 68.0,
        "current": 14.0,
        "rpm": 1500.0,
        **overrides,
    }


def _post_raw(api, body):
    """Send escaped JSON and report server errors as 500, as a deployed server would."""
    from fastapi.testclient import TestClient

    client = TestClient(api.app, raise_server_exceptions=False)
    return client.post(
        "/predict", content=json.dumps(body), headers={"content-type": "application/json"}
    )


@pytest.mark.parametrize(
    "timestamp",
    [
        "NaT",
        "nan",
        "",
        "not a timestamp",
        "2025-02-30T00:00:00Z",
        "2025-01-01T25:00:00Z",
        "99999-01-01T00:00:00Z",
        "2025-01-01T00:00:00",
        "2025-01-01T00:00:00+07:00",
        "\ud83d",
    ],
)
def test_invalid_timestamps_return_422(timestamp):
    api, _ = _api_client()
    for body in (
        _reading(timestamp=timestamp),
        _reading(history=[_reading(timestamp=timestamp)]),
    ):
        response = _post_raw(api, body)
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"][-1] == "timestamp"


@pytest.mark.parametrize(
    "body",
    [_reading(rpm=float("nan")), _reading(machine_id="\ud83d"), {**_reading(), "\ud83d": 1}],
    ids=["nan-sensor", "surrogate-machine-id", "surrogate-extra-key"],
)
def test_rejected_input_that_cannot_be_echoed_returns_422(body):
    api, _ = _api_client()
    response = _post_raw(api, body)
    assert response.status_code == 422
    assert response.json()["detail"]


class _StubModel:
    def predict_proba(self, features):
        return [0.5] * len(features)


def test_model_is_loaded_once_across_concurrent_requests(monkeypatch, tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor

    api, client = _api_client()
    path = tmp_path / "model.joblib"
    path.touch()
    loads = []

    def slow_load(source):
        loads.append(source)
        time.sleep(0.1)
        return _StubModel()

    monkeypatch.setattr(api, "MODEL_PATH", path)
    monkeypatch.setattr(api.joblib, "load", slow_load)
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda _: client.post("/predict", json=_reading()), range(4)))
    responses.append(client.post("/predict", json=_reading()))
    assert [response.json()["status"] for response in responses] == ["ok"] * 5
    assert loads == [path]


def test_model_added_after_first_request_is_picked_up(monkeypatch, tmp_path):
    api, client = _api_client()
    path = tmp_path / "model.joblib"
    monkeypatch.setattr(api, "MODEL_PATH", path)
    monkeypatch.setattr(api.joblib, "load", lambda source: _StubModel())
    assert client.post("/predict", json=_reading()).json()["status"] == "unavailable"
    path.touch()
    assert client.post("/predict", json=_reading()).json()["status"] == "ok"


@pytest.mark.parametrize("prior_hours", range(6))
def test_response_reports_whether_history_was_complete(monkeypatch, tmp_path, prior_hours):
    api, client = _api_client()
    path = tmp_path / "model.joblib"
    path.touch()
    monkeypatch.setattr(api, "MODEL_PATH", path)
    monkeypatch.setattr(api.joblib, "load", lambda source: _StubModel())
    history = [
        _reading(timestamp=f"2025-01-01T{hour:02d}:00:00Z") for hour in range(6 - prior_hours, 6)
    ]
    body = _reading(timestamp="2025-01-01T06:00:00Z", history=history)
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    assert response.json()["history_complete"] is (prior_hours == 5)
