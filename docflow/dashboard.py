import os

import httpx
import pandas as pd
import streamlit as st

from docflow import db

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000/extract")
HUMAN_COST_USD = 0.50  

st.set_page_config(page_title="DocFlow AI", page_icon="🧾", layout="wide")
st.title("🧾 DocFlow AI")
st.caption("AI reads receipts, checks them, and sends only the doubtful ones to Ravi.")


# 1. Upload a receipt
st.header("1. Upload a receipt")
uploaded = st.file_uploader("Receipt photo", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    left, right = st.columns(2)
    left.image(uploaded)

    with st.spinner("Reading the receipt..."):
        response = httpx.post(API_URL, files={"file": (uploaded.name, uploaded.getvalue())}, timeout=300)
    result = response.json()
    checks = result["checks"]

    right.subheader("Handled by: " + result["handled_by"])
    right.write("Time: " + str(result["seconds"]) + " s | Cache hit: " + str(result["cache_hit"]))
    right.write("Junior confidence: " + str(checks["junior_confidence"]))
    right.write(("✅" if checks["junior_math_ok"] else "❌") + " Junior math check")
    if checks["senior_math_ok"] is not None:
        right.write(("✅" if checks["senior_math_ok"] else "❌") + " Senior math check")
    right.write("🚩 Duplicate!" if checks["duplicate"] else "✅ Not a duplicate")
    if result["note"]:
        right.warning(result["note"])
    right.json(result["receipt"])


# 2. Manager view
st.header("2. Manager view")
conn = db.connect()
rows = conn.execute("SELECT handled_by, seconds, cost_usd, cache_hit FROM requests").fetchall()
data = pd.DataFrame(rows, columns=["handled_by", "seconds", "cost_usd", "cache_hit"])

if len(data) == 0:
    st.info("No receipts yet. Upload one above.")
else:
    total = len(data)
    ai_cost = data["cost_usd"].sum()
    human_only_cost = total * HUMAN_COST_USD

    a, b, c, d = st.columns(4)
    a.metric("Receipts processed", total)
    b.metric("Sent to human", str(round((data["handled_by"] == "human").mean() * 100)) + " %")
    c.metric("Total cost (est.)", "$" + str(round(ai_cost, 2)))
    d.metric("Saved vs all-human (est.)", "$" + str(round(human_only_cost - ai_cost, 2)))

    left, right = st.columns(2)
    left.subheader("Who handled the receipts (%)")
    share = data["handled_by"].value_counts(normalize=True) * 100
    left.bar_chart(share)

    right.subheader("Average seconds per route")
    right.bar_chart(data.groupby("handled_by")["seconds"].mean())

    st.caption("Costs are estimates: junior $0.0001, senior $0.002, human $0.50 per receipt (Ravi 2 min at $15/hour).")