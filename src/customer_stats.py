"""Customer statistics feature (Ryan).

This file is self-contained: it only imports get_connection from the shared
core (src/database.py) and does not modify any core file.

  1. Settings (database path, column names)
  2. Pure functions that take a DataFrame (easy to unit test)
  3. A small TTL cache for this feature's API responses
  4. FastAPI router with the /stats endpoints
"""
import csv
import io
import logging
import time
from datetime import datetime

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from src.database import get_connection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- 1. settings
DB_PATH = "customers.db"
TABLE = "customers"

SPEND_COLS = {
    "Wine": "MntWines",
    "Fruits": "MntFruits",
    "Meat": "MntMeatProducts",
    "Fish": "MntFishProducts",
    "Sweets": "MntSweetProducts",
    "Gold": "MntGoldProds",
}
CAMPAIGN_COLS = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "Response",
]
GROUPABLE = ["Education", "Marital_Status"]  # columns the user may group by


# ------------------------------------------------------- 2. pure functions
def _check_group(df: pd.DataFrame, group_by: str) -> None:
    if group_by not in GROUPABLE or group_by not in df.columns:
        raise ValueError(f"group_by must be one of {GROUPABLE}")


def overview(df: pd.DataFrame) -> dict:
    """Headline numbers for the top of the page."""
    spend_cols = [c for c in SPEND_COLS.values() if c in df.columns]
    if not spend_cols:
        raise ValueError("No spending columns found")
    avg_income = df["Income"].mean() if "Income" in df.columns else None
    return {
        "n_customers": int(len(df)),
        "avg_income": None if avg_income is None else round(float(avg_income), 2),
        "avg_total_spend": round(float(df[spend_cols].sum(axis=1).mean()), 2),
    }


def spending_by_category(df: pd.DataFrame, group_by: str | None = None) -> dict:
    """Average spend per product category, optionally split by a group column."""
    missing = [c for c in SPEND_COLS.values() if c not in df.columns]
    if missing:
        raise ValueError(f"Missing spending columns: {missing}")
    renamed = df.rename(columns={v: k for k, v in SPEND_COLS.items()})
    cats = list(SPEND_COLS)
    if group_by is None:
        return {"average_spend": renamed[cats].mean().round(2).to_dict()}
    _check_group(df, group_by)
    grouped = renamed.groupby(group_by)[cats].mean().round(2)
    return {"average_spend": grouped.to_dict(orient="index")}


def campaign_summary(df: pd.DataFrame) -> dict:
    """Acceptance rate per campaign and how many campaigns each customer accepted."""
    cols = [c for c in CAMPAIGN_COLS if c in df.columns]
    if not cols:
        raise ValueError("No campaign columns found")
    per_customer = df[cols].sum(axis=1)
    distribution = per_customer.value_counts().sort_index()
    return {
        "acceptance_rate": {c: round(float(v), 4) for c, v in df[cols].mean().items()},
        "campaigns_accepted_distribution": {
            int(k): int(v) for k, v in distribution.items()
        },
    }


def complaint_summary(df: pd.DataFrame, group_by: str | None = None) -> dict:
    """Total complaints and complaint rate, optionally per group."""
    if "Complain" not in df.columns:
        raise ValueError("Missing 'Complain' column")
    out = {
        "total_complaints": int(df["Complain"].sum()),
        "complaint_rate": round(float(df["Complain"].mean()), 4),
    }
    if group_by:
        _check_group(df, group_by)
        out["by_group"] = {
            k: int(v) for k, v in df.groupby(group_by)["Complain"].sum().items()
        }
    return out


def demographics(df: pd.DataFrame) -> dict:
    """Customer profile: age groups, income groups, and counts by category."""
    out = {}
    if "Year_Birth" in df.columns:
        age = datetime.now().year - df["Year_Birth"]
        bins = [0, 30, 40, 50, 60, 70, 200]
        labels = ["<30", "30-39", "40-49", "50-59", "60-69", "70+"]
        groups = pd.cut(age, bins=bins, labels=labels, right=False)
        out["age_groups"] = {
            str(k): int(v) for k, v in groups.value_counts().sort_index().items()
        }
    if "Income" in df.columns:
        bins = [0, 25000, 50000, 75000, 100000, float("inf")]
        labels = ["<25k", "25-50k", "50-75k", "75-100k", "100k+"]
        groups = pd.cut(df["Income"], bins=bins, labels=labels, right=False)
        out["income_groups"] = {
            str(k): int(v) for k, v in groups.value_counts().sort_index().items()
        }
    for col in GROUPABLE:
        if col in df.columns:
            out[col] = {str(k): int(v) for k, v in df[col].value_counts().items()}
    if not out:
        raise ValueError("No demographic columns found")
    return out


# ------------------------------------------------------------ 3. TTL cache
TTL_SECONDS = 90
_CACHE: dict = {}


def clear_cache() -> None:
    """Remove every cached stats response."""
    _CACHE.clear()


def _cache_get(key):
    hit = _CACHE.get(key)
    if hit is not None and time.time() - hit[0] < TTL_SECONDS:
        return hit[1]
    return None


def _cache_set(key, value) -> None:
    _CACHE[key] = (time.time(), value)


# --------------------------------------------------------- 4. API endpoints
router = APIRouter(prefix="/stats", tags=["stats"])


def load_customers() -> pd.DataFrame:
    try:
        connection = get_connection(DB_PATH)
        try:
            return pd.read_sql_query(f"SELECT * FROM {TABLE}", connection)
        finally:
            connection.close()
    except Exception as exc:
        logger.error(f"Could not load customer data: {exc}")
        raise HTTPException(
            status_code=500,
            detail=f"Could not load customer data ({exc}). "
            "Did you run: python scripts/load_customers.py ?",
        )


def _run(name: str, fn, **params):
    """Return a cached result if available; otherwise load data, compute, cache.

    The cache key is the endpoint name plus all request parameters, so
    different requests never share an entry. Entries expire after TTL_SECONDS.
    """
    key = (name, tuple(sorted(params.items())))
    cached_response = _cache_get(key)
    if cached_response is not None:
        logger.info(f"Stats served from cache: {name} {params}")
        return cached_response
    try:
        result = fn(load_customers(), *params.values())
    except ValueError as exc:
        logger.warning(f"Invalid stats request: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    _cache_set(key, result)
    logger.info(f"Stats computed: {name} {params}")
    return result


@router.get("/overview")
def get_overview():
    return _run("overview", overview)


@router.get("/spending")
def get_spending(group_by: str | None = None):
    return _run("spending", spending_by_category, group_by=group_by)


@router.get("/campaigns")
def get_campaigns():
    return _run("campaigns", campaign_summary)


@router.get("/complaints")
def get_complaints(group_by: str | None = None):
    return _run("complaints", complaint_summary, group_by=group_by)


@router.get("/demographics")
def get_demographics():
    return _run("demographics", demographics)


@router.post("/refresh")
def refresh_stats():
    """Clear cached stats (call after the customer data changes)."""
    clear_cache()
    return {"status": "cache cleared"}


REQUIRED_COLUMNS = list(SPEND_COLS.values()) + ["Complain"]


@router.post("/upload")
async def upload_customers(file: UploadFile = File(...)):
    """Load a customer CSV into SQLite (replacing the current table).

    The cache is cleared afterwards because the underlying data changed.
    """
    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        logger.warning(f"Unsupported file type: {filename}")
        raise HTTPException(status_code=400, detail="Only CSV files are accepted")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents), sep=None, engine="python")
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        csv.Error,
    ) as exc:
        logger.warning(f"Could not parse CSV: {exc}")
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV file contains no data rows")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required columns: {missing}")

    df = df.drop_duplicates()
    connection = get_connection(DB_PATH)
    try:
        df.to_sql(TABLE, connection, if_exists="replace", index=False)
    finally:
        connection.close()

    clear_cache()
    logger.info(f"Uploaded customers: filename={filename}, rows={len(df)}")
    return {"filename": filename, "rows": len(df), "columns": len(df.columns)}
