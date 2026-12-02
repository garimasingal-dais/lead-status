"""Offline API tests: score_lead is stubbed, so no network or real key is used."""
import pytest
from fastapi.testclient import TestClient

import app as app_module
import lead_scoring

client = TestClient(app_module.app)
HEADERS = {"X-API-Key": "secret"}


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")
    monkeypatch.setenv("PERPLEXITY_API_KEY", "fake")

    def fake(name, email, website=""):
        return {"name": name, "email": email, "domain_used": None,
                "domain_source": "none", "category": "Cold", "total_score": 0,
                "breakdown": {}, "cost_usd": 0.01, "errors": [],
                "company": None, "person": None}
    monkeypatch.setattr(lead_scoring, "score_lead", fake)


def test_array_in_array_out_in_order():
    leads = [{"name": "A One", "email": "a@x.com"},
             {"name": "B Two", "email": "b@y.com", "website": "y.com"}]
    r = client.post("/score", json=leads, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert [x["email"] for x in body["results"]] == ["a@x.com", "b@y.com"]
    assert body["total_cost_usd"] == 0.02


def test_single_object_rejected():
    r = client.post("/score", json={"name": "A", "email": "a@x.com"}, headers=HEADERS)
    assert r.status_code == 422


def test_empty_and_oversized_rejected():
    assert client.post("/score", json=[], headers=HEADERS).status_code == 422
    big = [{"name": "A B", "email": "a@x.com"}] * 51
    assert client.post("/score", json=big, headers=HEADERS).status_code == 422


def test_auth_required():
    leads = [{"name": "A B", "email": "a@x.com"}]
    assert client.post("/score", json=leads).status_code == 401
