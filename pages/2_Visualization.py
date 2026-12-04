"""Customer Statistics page (Ryan).

Needs the API running:  uvicorn main:app --reload
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Customer Statistics", layout="wide")


def get(path: str, **params):
    """Call the API; show a friendly error and return None on failure."""
    params = {k: v for k, v in params.items() if v}
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Can't reach the API. Is the FastAPI server running?")
    except requests.exceptions.HTTPError:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"API error: {detail}")
    except requests.exceptions.Timeout:
        st.error("The API took too long to respond.")
    return None


st.title("Customer Statistics")

# ---- load data through the API
st.sidebar.header("Load data")
uploaded = st.sidebar.file_uploader("Customer CSV", type="csv")
if uploaded is not None and st.sidebar.button("Upload to API"):
    try:
        resp = requests.post(
            f"{API_URL}/stats/upload",
            files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
            timeout=30,
        )
        if resp.ok:
            info = resp.json()
            st.sidebar.success(f"Loaded {info['rows']} rows")
        else:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            st.sidebar.error(f"Upload failed: {detail}")
    except requests.exceptions.ConnectionError:
        st.sidebar.error("Can't reach the API. Is the FastAPI server running?")

group_by = st.sidebar.selectbox(
    "Group by",
    [None, "Education", "Marital_Status"],
    format_func=lambda x: "No grouping" if x is None else x,
)

# ---- headline numbers
ov = get("/stats/overview")
if ov:
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{ov['n_customers']:,}")
    if ov["avg_income"] is not None:
        c2.metric("Avg income", f"${ov['avg_income']:,.0f}")
    c3.metric("Avg total spend", f"${ov['avg_total_spend']:,.0f}")

# ---- who are the customers
st.header("Who are our customers?")
demo = get("/stats/demographics")
if demo:
    left, right = st.columns(2)
    if "age_groups" in demo:
        left.subheader("Age groups")
        left.bar_chart(pd.Series(demo["age_groups"]))
    if "income_groups" in demo:
        right.subheader("Income groups")
        right.bar_chart(pd.Series(demo["income_groups"]))

# ---- what they buy
st.header("What do customers buy?")
sp = get("/stats/spending", group_by=group_by)
if sp:
    data = sp["average_spend"]
    st.caption("Average spend per customer by product category")
    st.bar_chart(pd.DataFrame(data) if group_by else pd.Series(data))

# ---- campaigns
st.header("How many campaigns did it take?")
cm = get("/stats/campaigns")
if cm:
    left, right = st.columns(2)
    left.subheader("Acceptance rate per campaign")
    left.bar_chart(pd.Series(cm["acceptance_rate"]))
    right.subheader("Customers by number of campaigns accepted")
    right.bar_chart(pd.Series(cm["campaigns_accepted_distribution"]))

# ---- complaints
st.header("Complaints")
cp = get("/stats/complaints", group_by=group_by)
if cp:
    st.write(
        f"**{cp['total_complaints']}** complaints "
        f"({cp['complaint_rate']:.2%} of customers)"
    )
    if "by_group" in cp:
        st.bar_chart(pd.Series(cp["by_group"]))
