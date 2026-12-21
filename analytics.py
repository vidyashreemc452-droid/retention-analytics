"""Pure-pandas analytics for the Customer Engagement & Retention project.

Kept separate from the Streamlit UI so the logic can be tested and reused.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "CustomerId", "CreditScore", "Geography", "Gender", "Age", "Tenure",
    "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
    "EstimatedSalary", "Exited",
]
BINARY_COLUMNS = ["HasCrCard", "IsActiveMember", "Exited"]
PRODUCT_SCORE = {1: 0.4, 2: 1.0, 3: 0.1, 4: 0.0}
RSI_TIERS = ["Weak (<30)", "Developing (30-50)", "Strong (50-70)", "Very strong (70+)"]
SEGMENTS = ["Active Engaged", "Active Low-Product", "Inactive Disengaged", "Inactive High-Balance"]
AGE_BANDS = ["<=30", "31-40", "41-50", "51-60", "60+"]


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of data-quality problems (empty list = clean)."""
    issues = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"Missing columns: {', '.join(missing)}"]
    nulls = int(df[REQUIRED_COLUMNS].isna().sum().sum())
    if nulls:
        issues.append(f"{nulls} missing values in required columns")
    if df["CustomerId"].duplicated().any():
        issues.append("Duplicate CustomerId values found")
    for c in BINARY_COLUMNS:
        if not set(df[c].dropna().unique()) <= {0, 1}:
            issues.append(f"{c} contains values other than 0/1")
    if not df["NumOfProducts"].between(1, 4).all():
        issues.append("NumOfProducts outside the expected 1-4 range")
    return issues


def load_data(source) -> pd.DataFrame:
    """Load from a path or file-like object."""
    return pd.read_csv(source)


def add_features(df: pd.DataFrame, hb_threshold: float) -> pd.DataFrame:
    """Add engagement, balance and relationship-strength features."""
    d = df.copy()
    d["Status"] = np.where(d["IsActiveMember"] == 1, "Active", "Inactive")
    d["HighBalance"] = d["Balance"] >= hb_threshold
    d["Segment"] = np.select(
        [
            (d["IsActiveMember"] == 0) & d["HighBalance"],
            d["IsActiveMember"] == 0,
            d["NumOfProducts"] == 1,
        ],
        ["Inactive High-Balance", "Inactive Disengaged", "Active Low-Product"],
        default="Active Engaged",
    )
    d["BalanceSalaryRatio"] = d["Balance"] / d["EstimatedSalary"].replace(0, np.nan)
    d["AgeBand"] = pd.cut(
        d["Age"], [0, 30, 40, 50, 60, 200], labels=AGE_BANDS
    ).astype(str)
    d["Card"] = np.where(d["HasCrCard"] == 1, "Has card", "No card")
    d["RSI"] = rsi_score(
        d["IsActiveMember"], d["NumOfProducts"], d["HasCrCard"], d["Tenure"]
    )
    d["RSITier"] = rsi_tier(d["RSI"])
    return d


def rsi_score(active, products, card, tenure):
    """Relationship Strength Index (0-100)."""
    products = pd.Series(products) if not isinstance(products, pd.Series) else products
    ps = products.map(PRODUCT_SCORE)
    return 100 * (0.35 * active + 0.45 * ps + 0.10 * card + 0.10 * tenure / 10)


def rsi_tier(rsi):
    return pd.cut(
        rsi, [-1, 30, 50, 70, 101], labels=RSI_TIERS
    ).astype(str)


def _rate(s: pd.Series):
    return float(s.mean()) if len(s) else None


def kpis(d: pd.DataFrame) -> dict:
    """Headline KPIs for the (filtered) customer set. None = not computable."""
    out = {"customers": len(d), "churn_rate": None, "err": None, "pdi": None,
           "cc_score_pp": None, "hbdr": None, "hb_customers": 0, "hb_inactive_churn": None}
    if d.empty:
        return out
    out["churn_rate"] = _rate(d["Exited"])
    a = d.loc[d["IsActiveMember"] == 1, "Exited"]
    i = d.loc[d["IsActiveMember"] == 0, "Exited"]
    if len(a) and len(i) and a.mean() > 0:
        out["err"] = float(i.mean() / a.mean())
    one = d.loc[d["NumOfProducts"] == 1, "Exited"]
    two = d.loc[d["NumOfProducts"] == 2, "Exited"]
    if len(one) and len(two) and one.mean() < 1:
        out["pdi"] = float((1 - two.mean()) / (1 - one.mean()))
    card = d.loc[d["HasCrCard"] == 1, "Exited"]
    nocard = d.loc[d["HasCrCard"] == 0, "Exited"]
    if len(card) and len(nocard):
        out["cc_score_pp"] = float(((1 - card.mean()) - (1 - nocard.mean())) * 100)
    hb = d[d["HighBalance"]]
    out["hb_customers"] = len(hb)
    if len(hb):
        out["hbdr"] = float((hb["IsActiveMember"] == 0).mean())
        hbi = hb.loc[hb["IsActiveMember"] == 0, "Exited"]
        out["hb_inactive_churn"] = _rate(hbi)
    return out


def churn_by(d: pd.DataFrame, col: str, order: list | None = None) -> pd.DataFrame:
    g = d.groupby(col, observed=True)["Exited"].agg(Customers="size", Churned="sum", ChurnRate="mean")
    g["ChurnRate"] = g["ChurnRate"] * 100
    g = g.reset_index()
    g[col] = g[col].astype(str)
    if order:
        g[col] = pd.Categorical(g[col], categories=[str(o) for o in order], ordered=True)
        g = g.sort_values(col)
        g[col] = g[col].astype(str)
    return g.reset_index(drop=True)


def churn_by2(d: pd.DataFrame, col: str, group: str, order: list | None = None) -> pd.DataFrame:
    g = d.groupby([col, group], observed=True)["Exited"].agg(Customers="size", Churned="sum", ChurnRate="mean")
    g["ChurnRate"] = g["ChurnRate"] * 100
    g = g.reset_index()
    g[col] = g[col].astype(str)
    if order:
        g[col] = pd.Categorical(g[col], categories=[str(o) for o in order], ordered=True)
        g = g.sort_values([col, group])
        g[col] = g[col].astype(str)
    return g.reset_index(drop=True)


def segment_table(d: pd.DataFrame) -> pd.DataFrame:
    t = churn_by(d, "Segment", SEGMENTS)
    t["Share"] = t["Customers"] / max(len(d), 1) * 100
    avg = d.groupby("Segment")["Balance"].mean().rename("AvgBalance")
    t = t.merge(avg, left_on="Segment", right_index=True, how="left")
    return t


def watch_list(d: pd.DataFrame, include_churned: bool = False) -> pd.DataFrame:
    """Inactive high-balance customers. By default only those still with the bank."""
    w = d[(d["IsActiveMember"] == 0) & d["HighBalance"]]
    if not include_churned:
        w = w[w["Exited"] == 0]
    cols = ["CustomerId", "Geography", "Gender", "Age", "Tenure", "Balance",
            "EstimatedSalary", "BalanceSalaryRatio", "NumOfProducts", "HasCrCard", "RSI", "Exited"]
    return w[cols].sort_values("Balance", ascending=False).reset_index(drop=True)


def balance_value_at_risk(d: pd.DataFrame) -> dict:
    """Balances held by inactive premium customers and balances already lost."""
    p = d[(d["IsActiveMember"] == 0) & d["HighBalance"]]
    churned_total = d.loc[d["Exited"] == 1, "Balance"].sum()
    lost = p.loc[p["Exited"] == 1, "Balance"].sum()
    return {
        "customers": len(p),
        "balance": float(p["Balance"].sum()),
        "still_with_bank": int((p["Exited"] == 0).sum()),
        "balance_still_with_bank": float(p.loc[p["Exited"] == 0, "Balance"].sum()),
        "balance_lost": float(lost),
        "share_of_all_lost": float(lost / churned_total) if churned_total else None,
    }


def sticky_profile(d: pd.DataFrame) -> dict:
    s = d[(d["IsActiveMember"] == 1) & (d["NumOfProducts"] == 2)]
    return {"customers": len(s), "share": len(s) / max(len(d), 1),
            "churn_rate": _rate(s["Exited"])}
