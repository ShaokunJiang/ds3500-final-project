"""Tests for Ryan's customer statistics feature.

Run from the project root:  python -m pytest tests/test_customer_stats.py
"""
import sqlite3

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import customer_stats
from src.customer_stats import (
    campaign_summary,
    complaint_summary,
    demographics,
    overview,
    spending_by_category,
)


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "Year_Birth": [1990, 1980, 1970, 1960],
            "Education": ["Graduation", "Graduation", "PhD", "PhD"],
            "Marital_Status": ["Single", "Married", "Single", "Married"],
            "Income": [20000, 40000, 60000, 80000],
            "MntWines": [100, 200, 300, 400],
            "MntFruits": [10, 10, 10, 10],
            "MntMeatProducts": [0, 0, 0, 0],
            "MntFishProducts": [5, 5, 5, 5],
            "MntSweetProducts": [1, 1, 1, 1],
            "MntGoldProds": [2, 2, 2, 2],
            "AcceptedCmp1": [1, 0, 0, 0],
            "AcceptedCmp2": [0, 0, 0, 0],
            "AcceptedCmp3": [1, 0, 0, 0],
            "AcceptedCmp4": [0, 0, 0, 0],
            "AcceptedCmp5": [0, 0, 0, 0],
            "Response": [0, 0, 1, 0],
            "Complain": [0, 1, 0, 0],
        }
    )


# ---------------------------------------------------------- pure functions
def test_overview(df):
    out = overview(df)
    assert out["n_customers"] == 4
    assert out["avg_income"] == 50000.0


def test_spending_average(df):
    assert spending_by_category(df)["average_spend"]["Wine"] == 250.0


def test_spending_grouped(df):
    out = spending_by_category(df, group_by="Education")["average_spend"]
    assert out["PhD"]["Wine"] == 350.0


def test_spending_rejects_bad_group(df):
    with pytest.raises(ValueError):
        spending_by_category(df, group_by="MntWines")


def test_campaign_distribution(df):
    dist = campaign_summary(df)["campaigns_accepted_distribution"]
    assert dist == {0: 2, 1: 1, 2: 1}


def test_complaints(df):
    out = complaint_summary(df)
    assert out["total_complaints"] == 1
    assert out["complaint_rate"] == 0.25


def test_demographics_counts(df):
    out = demographics(df)
    assert sum(out["income_groups"].values()) == 4
    assert out["Education"] == {"Graduation": 2, "PhD": 2}


# --------------------------------------------------------------- API + cache
def make_client(db_path, monkeypatch):
    monkeypatch.setattr(customer_stats, "DB_PATH", str(db_path))
    customer_stats.clear_cache()
    app = FastAPI()
    app.include_router(customer_stats.router)
    return TestClient(app)


@pytest.fixture
def client(df, tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    connection = sqlite3.connect(db)
    try:
        df.to_sql("customers", connection, index=False)
    finally:
        connection.close()
    yield make_client(db, monkeypatch)
    customer_stats.clear_cache()


def count_loads(monkeypatch):
    """Wrap load_customers so a test can count how often the database is read."""
    calls = {"n": 0}
    real_load = customer_stats.load_customers

    def counting_load():
        calls["n"] += 1
        return real_load()

    monkeypatch.setattr(customer_stats, "load_customers", counting_load)
    return calls


def test_api_overview(client):
    r = client.get("/stats/overview")
    assert r.status_code == 200
    assert r.json()["n_customers"] == 4


def test_api_spending_grouped(client):
    r = client.get("/stats/spending", params={"group_by": "Education"})
    assert r.status_code == 200
    assert "PhD" in r.json()["average_spend"]


def test_api_bad_group_returns_400(client):
    r = client.get("/stats/spending", params={"group_by": "Income"})
    assert r.status_code == 400


def test_api_missing_table_returns_500(tmp_path, monkeypatch):
    client = make_client(tmp_path / "empty.db", monkeypatch)
    assert client.get("/stats/overview").status_code == 500


def test_repeated_request_uses_cache(client, monkeypatch):
    calls = count_loads(monkeypatch)
    client.get("/stats/spending")
    client.get("/stats/spending")
    assert calls["n"] == 1  # second identical request came from the cache

    client.get("/stats/spending", params={"group_by": "Education"})
    assert calls["n"] == 2  # different parameters -> different cache key


def test_refresh_clears_cache(client, monkeypatch):
    calls = count_loads(monkeypatch)
    client.get("/stats/overview")
    client.post("/stats/refresh")
    client.get("/stats/overview")
    assert calls["n"] == 2


# ------------------------------------------------------------------ upload
def csv_bytes(df):
    return df.to_csv(index=False).encode()


def test_upload_loads_data(df, tmp_path, monkeypatch):
    client = make_client(tmp_path / "up.db", monkeypatch)
    assert client.get("/stats/overview").status_code == 500  # no data yet

    r = client.post(
        "/stats/upload",
        files={"file": ("customers.csv", csv_bytes(df), "text/csv")},
    )
    assert r.status_code == 200
    assert r.json()["rows"] == 4
    assert client.get("/stats/overview").json()["n_customers"] == 4


def test_upload_clears_cache(client, df):
    assert client.get("/stats/overview").json()["n_customers"] == 4
    bigger = pd.concat([df, df.assign(MntWines=[1, 2, 3, 4])], ignore_index=True)
    client.post(
        "/stats/upload",
        files={"file": ("customers.csv", csv_bytes(bigger), "text/csv")},
    )
    assert client.get("/stats/overview").json()["n_customers"] == 8


def test_upload_rejects_non_csv(client):
    r = client.post("/stats/upload", files={"file": ("data.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_upload_rejects_missing_columns(client):
    r = client.post(
        "/stats/upload",
        files={"file": ("customers.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert r.status_code == 400
