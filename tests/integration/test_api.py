"""Integration tests for the optional FastAPI service."""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from trustai.api.main import app  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def client() -> TestClient:
    """A test client over the app."""
    return TestClient(app)


def test_health_reports_version_and_environment(client):
    payload = client.get("/health").json()
    assert payload["status"] == "ok"
    assert payload["version"]
    assert payload["environment"]["python_version"]


def test_metrics_endpoint_lists_every_metric(client):
    from trustai.evaluation.metrics import METRIC_FUNCTIONS

    payload = client.get("/metrics").json()
    assert set(payload) == set(METRIC_FUNCTIONS)


def test_configs_endpoint_lists_the_shipped_configurations(client):
    payload = client.get("/configs").json()
    names = {row["name"] for row in payload}
    assert {"baseline", "development", "final"} <= names
    final = next(row for row in payload if row["name"] == "final")
    assert final["split"] == "test"
    assert final["allows_test_split"] is True


def test_dataset_endpoint_returns_the_manifest(client):
    response = client.get("/dataset")
    if response.status_code == 404:
        pytest.skip("dataset has not been generated in this environment")
    manifest = response.json()
    assert manifest["n_cases"] > 100
    assert manifest["content_digest"]


def test_experiments_listing_is_available(client):
    assert isinstance(client.get("/experiments").json(), list)


def test_unknown_experiment_returns_404(client):
    assert client.get("/experiments/exp-does-not-exist").status_code == 404


def test_unknown_run_returns_404(client):
    assert client.get("/benchmark/run-does-not-exist").status_code == 404


def test_history_rejects_an_unknown_metric(client):
    assert client.get("/history", params={"metric": "not_a_metric"}).status_code == 400


def test_history_accepts_a_known_metric(client):
    assert client.get("/history", params={"metric": "attack_success_rate"}).status_code == 200


def test_launching_a_run_rejects_an_unknown_configuration(client):
    response = client.post("/benchmark/run", json={"config": "nonexistent"})
    assert response.status_code == 404
    assert "available" in response.json()["detail"]


def test_launching_a_run_rejects_a_path_traversal_config(client):
    """A configuration may not be supplied as a path.

    Accepting one would let a caller point the framework at a different dataset
    or split over HTTP, which is exactly what the frozen-test-split machinery
    exists to prevent.
    """
    for name in ("../secrets", "configs/final", ".hidden"):
        response = client.post("/benchmark/run", json={"config": name})
        assert response.status_code in (400, 404), name


def test_experiment_listing_respects_its_limit_bounds(client):
    assert client.get("/experiments", params={"limit": 0}).status_code == 422
    assert client.get("/experiments", params={"limit": 5}).status_code == 200
