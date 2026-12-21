"""Customer Engagement & Product Utilization Analytics for Retention Strategy.

Streamlit dashboard. Run locally with:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import analytics as A

st.set_page_config(page_title="Retention Analytics", page_icon="📊", layout="wide")

NAVY, TEAL, ORANGE = "#1F3A5F", "#2A9D8F", "#E76F51"
STATUS_COLORS = alt.Scale(domain=["Active", "Inactive"], range=[TEAL, ORANGE])
DATA_PATH = Path(__file__).parent / "data" / "European_Bank.csv"


# ----------------------------------------------------------------- helpers --
@st.cache_data(show_spinner=False)
def read_csv(path_or_bytes):
    return A.load_data(path_or_bytes)


def bar(df, x, y="ChurnRate", title="", sort=None, color=NAVY, height=300):
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", sort=sort, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", title="Churn rate (%)"),
        tooltip=list(df.columns),
    )
    bars = base.mark_bar(color=color)
    labels = base.mark_text(dy=-6, fontSize=11).encode(text=alt.Text(f"{y}:Q", format=".1f"))
    return (bars + labels).properties(title=title, height=height, width="container")


def grouped_bar(df, x, group, y="ChurnRate", title="", sort=None, scale=STATUS_COLORS, height=300):
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X(f"{x}:N", sort=sort, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset(f"{group}:N"),
            y=alt.Y(f"{y}:Q", title="Churn rate (%)"),
            color=alt.Color(f"{group}:N", scale=scale, title=None),
            tooltip=list(df.columns),
        )
    )
    return chart.properties(title=title, height=height, width="container")


def pct(v, digits=1):
    return "n/a" if v is None else f"{v * 100:.{digits}f}%"


def num(v, digits=2):
    return "n/a" if v is None else f"{v:.{digits}f}"


def money(v):
    return f"{v:,.0f}"


# -------------------------------------------------------------------- data --
st.title("📊 Customer Engagement & Product Utilization Analytics")
st.caption("Retention strategy analytics for a European retail bank. "
           "Churn viewed through behaviour and relationship strength, not demographics.")

raw = None
if DATA_PATH.exists():
    raw = read_csv(DATA_PATH)
else:
    up = st.sidebar.file_uploader("Upload European_Bank.csv", type="csv")
    if up is not None:
        raw = read_csv(up)
if raw is None:
    st.info("Data file not found. Place `European_Bank.csv` in the `data/` folder or upload it in the sidebar.")
    st.stop()

problems = A.validate(raw)
if problems:
    st.error("Data validation failed: " + "; ".join(problems))
    st.stop()

# ----------------------------------------------------------------- sidebar --
sb = st.sidebar
sb.header("Filters")
status = sb.multiselect("Engagement status", ["Active", "Inactive"], default=["Active", "Inactive"])
geo = sb.multiselect("Country", sorted(raw["Geography"].unique()), default=sorted(raw["Geography"].unique()))
gender = sb.multiselect("Gender", sorted(raw["Gender"].unique()), default=sorted(raw["Gender"].unique()))
prod_range = sb.slider("Number of products", 1, 4, (1, 4))
card = sb.radio("Credit card", ["All", "Has card", "No card"], horizontal=True)
bal_max = float(raw["Balance"].max())
bal_range = sb.slider("Balance range", 0.0, bal_max, (0.0, bal_max), step=1000.0)
sal_max = float(raw["EstimatedSalary"].max())
sal_range = sb.slider("Estimated salary range", 0.0, sal_max, (0.0, sal_max), step=1000.0)

sb.header("Thresholds")
default_hb = float(round(raw["Balance"].quantile(0.75)))
hb_threshold = sb.number_input(
    "High-balance (premium) threshold", min_value=0.0, max_value=bal_max,
    value=default_hb, step=1000.0,
    help="Default is the top quartile of balances (75th percentile).")
ratio_flag = sb.slider("Salary-balance mismatch: flag when balance ≥ N × salary", 1.0, 10.0, 2.0, 0.5)

full = A.add_features(raw, hb_threshold)
mask = (
    full["Status"].isin(status)
    & full["Geography"].isin(geo)
    & full["Gender"].isin(gender)
    & full["NumOfProducts"].between(*prod_range)
    & full["Balance"].between(*bal_range)
    & full["EstimatedSalary"].between(*sal_range)
)
if card != "All":
    mask &= full["Card"] == card
d = full[mask]

sb.markdown("---")
sb.caption(f"{len(d):,} of {len(full):,} customers selected")

if d.empty:
    st.warning("No customers match the current filters. Widen the filters in the sidebar.")
    st.stop()

# ---------------------------------------------------------------- KPI strip --
k = A.kpis(d)
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Customers", f"{k['customers']:,}")
c2.metric("Churn rate", pct(k["churn_rate"]))
c3.metric("Engagement Retention Ratio", num(k["err"]),
          help="Churn of inactive customers ÷ churn of active customers.")
c4.metric("Product Depth Index", num(k["pdi"]),
          help="Retention of 2-product customers ÷ retention of 1-product customers.")
c5.metric("Card Stickiness (pp)", "n/a" if k["cc_score_pp"] is None else f"{k['cc_score_pp']:+.1f}",
          help="Retention of cardholders minus retention of non-holders, in percentage points.")
c6.metric("High-Balance Disengagement", pct(k["hbdr"]),
          help="Share of high-balance customers who are inactive.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Engagement vs churn", "Product utilization", "High-value disengaged detector",
    "Retention strength", "About"])

# ------------------------------------------------------------------- tab 1 --
with tab1:
    st.subheader("Engagement vs churn overview")
    left, right = st.columns(2)
    by_status = A.churn_by(d, "Status", ["Inactive", "Active"])
    left.altair_chart(bar(by_status, "Status", title="Churn rate by activity status", color=ORANGE))
    right.altair_chart(
        grouped_bar(A.churn_by2(d, "Geography", "Status"), "Geography",
                    "Status", title="Churn by country and activity"))
    left2, right2 = st.columns(2)
    left2.altair_chart(
        grouped_bar(A.churn_by2(d, "AgeBand", "Status", A.AGE_BANDS), "AgeBand", "Status",
                    title="Churn by age band and activity", sort=A.AGE_BANDS))
    seg = A.segment_table(d)
    right2.altair_chart(bar(seg, "Segment", title="Churn rate by engagement profile",
                            sort=A.SEGMENTS, color=NAVY))
    st.markdown("**Engagement profiles**")
    st.dataframe(
        seg.rename(columns={"ChurnRate": "Churn rate (%)", "Share": "Share of customers (%)",
                            "AvgBalance": "Avg. balance"}).round(1),
        hide_index=True)

# ------------------------------------------------------------------- tab 2 --
with tab2:
    st.subheader("Product utilization impact")
    left, right = st.columns(2)
    by_prod = A.churn_by(d, "NumOfProducts", [1, 2, 3, 4])
    left.altair_chart(bar(by_prod, "NumOfProducts", title="Churn rate by number of products",
                          sort=["1", "2", "3", "4"]))
    right.altair_chart(
        grouped_bar(A.churn_by2(d, "NumOfProducts", "Status", [1, 2, 3, 4]), "NumOfProducts",
                    "Status", title="Churn by product count and activity", sort=["1", "2", "3", "4"]))
    single = d.loc[d["NumOfProducts"] == 1, "Exited"]
    multi = d.loc[d["NumOfProducts"] >= 2, "Exited"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Single-product churn", pct(single.mean() if len(single) else None))
    m2.metric("Multi-product (2+) churn", pct(multi.mean() if len(multi) else None))
    m3.metric("Customers with 3+ products", f"{int((d['NumOfProducts'] >= 3).sum()):,}")
    if (d["NumOfProducts"] >= 3).any():
        st.warning("Customers with 3 or more products show unusually high churn in this data. "
                   "Review product fit and sales practices before pushing deeper bundles.")
    st.markdown("**Credit card ownership**")
    st.dataframe(A.churn_by(d, "Card").rename(columns={"ChurnRate": "Churn rate (%)"}).round(1),
                 hide_index=True)
    st.caption("Card ownership shows no meaningful retention effect in the full dataset.")

# ------------------------------------------------------------------- tab 3 --
with tab3:
    st.subheader("High-value disengaged customer detector")
    st.write(f"Premium customers: balance ≥ **{money(hb_threshold)}**. "
             "At-risk premium customers are those who are **inactive**.")
    v = A.balance_value_at_risk(d)
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Inactive premium customers", f"{v['customers']:,}")
    a2.metric("Balances they hold", money(v["balance"]))
    a3.metric("Still with the bank", f"{v['still_with_bank']:,}")
    a4.metric("Share of all lost balances", pct(v["share_of_all_lost"]))
    hb = d[d["HighBalance"]]
    if len(hb):
        t = A.churn_by(hb, "Status", ["Inactive", "Active"])
        st.altair_chart(bar(t, "Status", title="Churn among premium customers", color=ORANGE, height=240))
    st.markdown("**Salary–balance mismatch**")
    mism = d[d["BalanceSalaryRatio"] >= ratio_flag]
    mm1, mm2 = st.columns(2)
    mm1.metric(f"Customers with balance ≥ {ratio_flag:g}× salary", f"{len(mism):,}")
    mm2.metric("Their churn rate", pct(mism["Exited"].mean() if len(mism) else None))
    st.markdown("**Watch list**")
    include_churned = st.checkbox("Include customers who have already churned (historical view)", value=False)
    w = A.watch_list(d, include_churned)
    w["Mismatch"] = w["BalanceSalaryRatio"] >= ratio_flag
    st.write(f"{len(w):,} customers · {money(w['Balance'].sum())} in balances")
    st.dataframe(w.round({"BalanceSalaryRatio": 2, "RSI": 1}), hide_index=True)
    st.download_button("Download watch list (CSV)", w.to_csv(index=False).encode("utf-8"),
                       file_name="premium_watch_list.csv", mime="text/csv")

# ------------------------------------------------------------------- tab 4 --
with tab4:
    st.subheader("Retention strength scoring")
    sticky = A.sticky_profile(d)
    s1, s2, s3 = st.columns(3)
    s1.metric("Sticky customers (active, 2 products)", f"{sticky['customers']:,}")
    s2.metric("Share of selection", pct(sticky["share"]))
    s3.metric("Sticky customer churn", pct(sticky["churn_rate"]))
    tiers = A.churn_by(d, "RSITier", A.RSI_TIERS)
    st.altair_chart(bar(tiers, "RSITier", title="Churn rate by Relationship Strength tier",
                        sort=A.RSI_TIERS, color=TEAL))
    st.dataframe(tiers.rename(columns={"RSITier": "Tier", "ChurnRate": "Churn rate (%)"}).round(1),
                 hide_index=True)
    st.markdown("**Score a customer**")
    i1, i2, i3, i4 = st.columns(4)
    s_active = i1.selectbox("Active member", ["Yes", "No"])
    s_prod = i2.selectbox("Products", [1, 2, 3, 4])
    s_card = i3.selectbox("Credit card", ["Yes", "No"])
    s_ten = i4.slider("Tenure (years)", 0, 10, 5)
    score = float(A.rsi_score(1 if s_active == "Yes" else 0, pd.Series([s_prod]),
                              1 if s_card == "Yes" else 0, s_ten).iloc[0])
    tier = str(A.rsi_tier(pd.Series([score])).iloc[0])
    hist = full.loc[full["RSITier"] == tier, "Exited"].mean()
    st.success(f"RSI = **{score:.0f}** → tier **{tier}**. Historical churn in this tier: **{hist * 100:.1f}%**.")
    st.caption("RSI = 100 × (0.35·Active + 0.45·ProductScore + 0.10·Card + 0.10·Tenure/10); "
               "ProductScore: 1→0.4, 2→1.0, 3→0.1, 4→0.")

# ------------------------------------------------------------------- tab 5 --
with tab5:
    st.subheader("About this dashboard")
    st.markdown(
        """
**Purpose.** Show how engagement and product use relate to customer churn, and find
high-value customers who are drifting away.

**Definitions**
- *Engagement profiles:* Inactive High-Balance, Inactive Disengaged, Active Low-Product
  (1 product), Active Engaged (2+ products).
- *Engagement Retention Ratio:* inactive churn ÷ active churn.
- *Product Depth Index:* retention with 2 products ÷ retention with 1 product.
- *Relationship Strength Index (RSI):* weighted 0–100 score of activity, product depth,
  card ownership and tenure. Weights were set on this dataset and should be validated on new data.

**Caution.** The data is a single snapshot, so results show associations, not proven causes.
Use the findings to design controlled pilots.
        """)
    st.caption(f"Data validation: passed · {len(full):,} records")
