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
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"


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
