"""Part B Task 4: Reconcile SQLite, pandas, and DuckDB query results and timings."""
# SQL rounds a half away from zero while pandas rounds it to the even digit,
# so the two engines can differ by 0.01 on an exact half (e.g., q08 S1861).
import csv
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


def _frames_match(df1, df2):
    if df1.shape != df2.shape or list(df1.columns) != list(df2.columns):
        return False
    for col in df1.columns:
        s1, s2 = df1[col], df2[col]
        if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
            if not np.allclose(s1.to_numpy(dtype=float), s2.to_numpy(dtype=float),
                               atol=0.01 + 1e-9, rtol=0, equal_nan=True):
                return False
        else:
            if not (s1.astype(str).reset_index(drop=True) == s2.astype(str).reset_index(drop=True)).all():
                return False
    return True


def _load_queries(path="queries.sql"):
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return dict(zip(parts[1::2], [s.strip().rstrip(";") for s in parts[2::2]]))


def main():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_sql_query("SELECT * FROM plans", con)
    subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
    queries = _load_queries()

    # Unpaged q01 count
    q01_unpaged = subscribers[
        subscribers["city"].isin(["Delhi", "Pune"])
        & subscribers["monthly_charges_inr"].between(600, 900)
        & subscribers["name"].str.startswith("A")
    ]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(q01_unpaged)}\n")

    # Save q09_features to outputs/subscriber_features.csv as well
    sql_q09 = pd.read_csv("outputs/sql_q09_features.csv")
    sql_q09.to_csv("outputs/subscriber_features.csv", index=False)

    # Recompute q02, q03, q05, q07, q08 in pandas
    def pd_q02():
        m = plans.merge(subscribers, on="plan_id", how="inner")
        g = m.groupby("plan_id", as_index=False).agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda x: 100.0 * x.sum() / len(x)),
        ).sort_values("plan_id").reset_index(drop=True)
        g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
        g["churn_rate_pct"] = g["churn_rate_pct"].round(2)
        return g

    def pd_q03():
        m = plans.merge(subscribers[["plan_id", "subscriber_id"]], on="plan_id", how="left")
        g = m.groupby(["plan_id", "plan_name"], as_index=False).agg(
            subscribers=("subscriber_id", "count")
        ).sort_values("plan_id").reset_index(drop=True)
        return g

    def pd_q05():
        b = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"].unique())
        r = set(tickets.loc[tickets["category"] == "router", "subscriber_id"].unique())
        return pd.DataFrame([{
            "n_union_all": len(b) + len(r),
            "n_union": len(b | r),
            "n_intersect": len(b & r),
            "n_billing_only": len(b - r),
        }])

    def pd_q07():
        df = subscribers.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                                     ascending=[True, False, True]).copy()
        df["row_num"] = df.groupby("city").cumcount() + 1
        df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
        df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
        df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
        cols = ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]
        return df[df["row_num"] <= 3][cols].reset_index(drop=True)

    def pd_q08():
        df = monthly_usage.sort_values(["subscriber_id", "month"]).copy()
        df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
        df["usage_3m_avg_gb"] = (
            df.groupby("subscriber_id")["data_gb"].rolling(3).mean().reset_index(level=0, drop=True).round(2)
        )
        oct_df = df[df["month"] == "2026-10"].copy()
        oct_df["usage_oct_gb"] = oct_df["data_gb"]
        oct_df["usage_change_pct"] = (
            100.0 * (oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) / oct_df["usage_sep_gb"]
        ).round(2)
        cols = ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
        return oct_df[cols].sort_values("subscriber_id").reset_index(drop=True)

    dcon = duckdb.connect()
    dcon.register("subscribers", subscribers)
    dcon.register("monthly_usage", monthly_usage)

    def duck_q07():
        return dcon.sql(queries["q07_top_per_city"]).df()

    def duck_q08():
        return dcon.sql(queries["q08_usage_trend"]).df()

    recon_rows = []
    checks = [
        ("q02_plan_summary", "pandas", pd_q02),
        ("q03_plan_leftjoin", "pandas", pd_q03),
        ("q05_set_operations", "pandas", pd_q05),
        ("q07_top_per_city", "pandas", pd_q07),
        ("q08_usage_trend", "pandas", pd_q08),
        ("q07_top_per_city", "duckdb", duck_q07),
    ]
    for qname, eng, fn in checks:
        sql_df = pd.read_csv(f"outputs/sql_{qname}.csv")
        other_df = fn()
        match = _frames_match(sql_df, other_df)
        recon_rows.append({
            "query": qname,
            "engine": eng,
            "rows_sql": len(sql_df),
            "rows_other": len(other_df),
            "match": match,
        })

    pd.DataFrame(recon_rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print("Wrote outputs/sql_pandas_reconciliation.csv")

    # Engine timing comparison for q07 and q08
    timing_rows = []
    for qname, pd_fn, duck_fn in [
        ("q07_top_per_city", pd_q07, duck_q07),
        ("q08_usage_trend", pd_q08, duck_q08),
    ]:
        t0 = time.perf_counter()
        pd.read_sql_query(queries[qname], con)
        timing_rows.append({"engine": "sqlite", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        pd_fn()
        timing_rows.append({"engine": "pandas", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        duck_fn()
        timing_rows.append({"engine": "duckdb", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

    pd.DataFrame(timing_rows).to_csv("outputs/engine_comparison.csv", index=False)
    print("Wrote outputs/engine_comparison.csv")
    con.close()


if __name__ == "__main__":
    main()
