VALID = {
    "type": "M",
    "air_temperature_k": 300.0,
    "process_temperature_k": 310.0,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40.0,
    "tool_wear_min": 100,
}


def test_health_with_model(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True, "model_version": "test-0"}


def test_predict_returns_expected_fields(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert body["failure_class"] in ("No failure", "Machine failure")
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["model_version"] == "test-0"
    assert body["warnings"] == []


def test_predict_warns_when_outside_training_range(client):
    response = client.post("/predict", json={**VALID, "air_temperature_k": 380.0})
    assert response.status_code == 200
    assert len(response.json()["warnings"]) == 1


def test_predict_rejects_bad_type(client):
    assert client.post("/predict", json={**VALID, "type": "X"}).status_code == 422


def test_predict_rejects_impossible_value(client):
    assert client.post("/predict", json={**VALID, "rotational_speed_rpm": -5}).status_code == 422


def test_predict_rejects_missing_field(client):
    bad = {k: v for k, v in VALID.items() if k != "torque_nm"}
    assert client.post("/predict", json=bad).status_code == 422


def test_health_without_model_still_ok(client_no_model):
    body = client_no_model.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False


def test_predict_without_model_returns_503(client_no_model):
    assert client_no_model.post("/predict", json=VALID).status_code == 503
