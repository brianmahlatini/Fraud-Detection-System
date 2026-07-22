"""API integration tests against a live TestClient + trained model."""
from __future__ import annotations


def test_health_reports_model_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["status"] == "ok"
    assert body["model_name"]


def test_score_single_persists_and_returns_decision(client, sample_txn):
    r = client.post("/api/v1/score", json=sample_txn)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["risk_band"] in {"LOW", "MEDIUM", "HIGH"}
    assert body["is_fraud_prediction"] in (0, 1)
    assert body["transaction_id"]

    # It should now be retrievable in the history.
    listed = client.get("/api/v1/transactions", params={"limit": 5}).json()
    assert listed["total"] >= 1
    ids = {item["transaction_id"] for item in listed["items"]}
    assert body["transaction_id"] in ids


def test_high_risk_transaction_scores_higher_than_low_risk(client, sample_txn):
    low = dict(sample_txn, amount=20.0, amount_to_avg_ratio=0.5, is_foreign=0,
               distance_from_home_km=3.0, hour=13, card_present=1,
               device_type="pos", txn_count_1h=0)
    high = dict(sample_txn, amount=9500.0, amount_to_avg_ratio=12.0, is_foreign=1,
                country="RU", distance_from_home_km=9000.0, hour=3,
                card_present=0, device_type="web", txn_count_1h=7,
                merchant_category="cash_advance")
    low_score = client.post("/api/v1/score", json=low).json()["risk_score"]
    high_score = client.post("/api/v1/score", json=high).json()["risk_score"]
    assert high_score > low_score


def test_batch_scoring(client, sample_txn):
    payload = {"transactions": [sample_txn for _ in range(5)]}
    r = client.post("/api/v1/score/batch", json=payload)
    assert r.status_code == 200
    assert len(r.json()) == 5


def test_explain_endpoint_returns_contributions(client, sample_txn):
    r = client.post("/api/v1/explain", json=sample_txn)
    assert r.status_code == 200
    body = r.json()
    assert "base_value" in body
    assert len(body["contributions"]) > 0
    assert body["contributions"][0]["direction"] in (
        "increases_risk",
        "decreases_risk",
    )


def test_explain_stored_transaction_by_id(client, sample_txn):
    scored = client.post("/api/v1/score", json=sample_txn).json()
    r = client.get(f"/api/v1/explain/{scored['transaction_id']}")
    assert r.status_code == 200
    assert r.json()["transaction_id"] == scored["transaction_id"]


def test_stats_endpoint(client, sample_txn):
    client.post("/api/v1/score", json=sample_txn)
    r = client.get("/api/v1/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["total_scored"] >= 1
    assert set(body["band_counts"]) == {"LOW", "MEDIUM", "HIGH"}
    assert 0.0 <= body["fraud_rate"] <= 1.0


def test_validation_rejects_bad_input(client, sample_txn):
    bad = dict(sample_txn, amount=-5)
    assert client.post("/api/v1/score", json=bad).status_code == 422

    bad2 = dict(sample_txn)
    del bad2["customer_id"]
    assert client.post("/api/v1/score", json=bad2).status_code == 422


def test_transactions_filter_by_band(client, sample_txn):
    client.post("/api/v1/score", json=sample_txn)
    r = client.get("/api/v1/transactions", params={"risk_band": "LOW"})
    assert r.status_code == 200
    for item in r.json()["items"]:
        assert item["risk_band"] == "LOW"
