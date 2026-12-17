"""Part A Tasks 2, 4, 5: Audit raw subscribers, clean all tables, and run imputation experiment."""
import csv
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import run_validation

MISSING_TOKENS = {"", "NA", "null", "None"}


def _is_missing_series(s):
    return s.str.strip().isin(MISSING_TOKENS)


def audit_raw(raw_path="data/raw_subscribers.csv", plans_path="data/plans.csv",
              out_path="outputs/audit_report.csv"):
    """Audit raw_subscribers.csv and write outputs/audit_report.csv."""
    df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    plans = pd.read_csv(plans_path, dtype=str, keep_default_na=False)
    valid_plans = set(plans["plan_id"])

    exact_dups = int(df.duplicated().sum())
    df_no_exact = df.drop_duplicates(keep="first")
    key_dups = int(df_no_exact["subscriber_id"].duplicated().sum())

    miss_tenure = int(_is_missing_series(df["tenure_months"]).sum())
    miss_charges = int(_is_missing_series(df["monthly_charges_inr"]).sum())
    miss_calls = int(_is_missing_series(df["support_calls_30d"]).sum())
    miss_plan = int(_is_missing_series(df["plan_id"]).sum())

    contract_distinct = int(df["contract"].nunique())
    city_distinct = int(df["city"].nunique())

    tenure_num = pd.to_numeric(df["tenure_months"].where(~_is_missing_series(df["tenure_months"])), errors="coerce")
    tenure_oor = int(((tenure_num < 1) | (tenure_num > 72)).sum())

    charges_num = pd.to_numeric(df["monthly_charges_inr"].where(~_is_missing_series(df["monthly_charges_inr"])), errors="coerce")
    charges_nonpos = int((charges_num <= 0).sum())

    billed_num = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    valid_for_bill = (
        tenure_num.notna() & (tenure_num >= 1) & (tenure_num <= 72) &
        charges_num.notna() & (charges_num > 0) & billed_num.notna()
    )
    billing_mismatch = int((billed_num[valid_for_bill] != tenure_num[valid_for_bill] * charges_num[valid_for_bill]).sum())

    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    unparseable_dates = int(parsed_dates.isna().sum())

    non_empty_plan = df["plan_id"].str.strip()
    unknown_plan = int(((non_empty_plan != "") & (~non_empty_plan.isin(valid_plans))).sum())

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups),
        ("missing_tenure_months", miss_tenure),
        ("missing_monthly_charges_inr", miss_charges),
        ("missing_support_calls_30d", miss_calls),
        ("missing_plan_id", miss_plan),
        ("contract_distinct_raw", contract_distinct),
        ("city_distinct_raw", city_distinct),
        ("tenure_out_of_range", tenure_oor),
        ("monthly_charges_not_positive", charges_nonpos),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plan),
    ]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.DataFrame(checks, columns=["check", "value"]).to_csv(out_path, index=False)
    print(f"Wrote {out_path}")
    return dict(checks)


def _clean_contract(val):
    if pd.isna(val):
        return np.nan
    s = str(val).lower().replace(" ", "-")
    if s == "mnth-to-month":
        return "month-to-month"
    return s


def _clean_phone(val):
    if pd.isna(val):
        return np.nan
    digits = re.sub(r"\D", "", str(val))
    return digits[-10:] if len(digits) >= 10 else digits


def clean_subscribers(raw_path="data/raw_subscribers.csv", plans_path="data/plans.csv"):
    """Clean raw_subscribers.csv according to Part A Task 4 rules. Returns (clean_df, rejected_list, stats)."""
    df = pd.read_csv(raw_path, dtype=str, keep_default_na=False).copy()
    plans = pd.read_csv(plans_path, dtype=str, keep_default_na=False)
    valid_plans = set(plans["plan_id"])

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].map(lambda x: " ".join(str(x).split()))

    # 2. Turn "", NA, null, None into missing in every column except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].replace(list(MISSING_TOKENS), np.nan)

    # 3. Normalise name, phone, contract, city
    df["name"] = df["name"].map(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].map(_clean_phone)
    df["contract"] = df["contract"].map(_clean_contract)
    df["city"] = df["city"].map(lambda x: x.title() if pd.notna(x) else x)

    # 4. Drop exact duplicates, then stale key duplicates (keep latest last_updated, tie -> later in file)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dropped = before_exact - len(df)

    df["_orig_order"] = np.arange(len(df))
    df = df.sort_values(["subscriber_id", "last_updated", "_orig_order"], kind="mergesort")
    before_key = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_dropped = before_key - len(df)
    df = df.drop(columns=["_orig_order"])

    # 5. Reject missing or unknown plan_id
    rejected = []
    missing_plan_mask = df["plan_id"].isna()
    unknown_plan_mask = (~missing_plan_mask) & (~df["plan_id"].isin(valid_plans))
    for sid in df.loc[missing_plan_mask, "subscriber_id"]:
        rejected.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
    for sid in df.loc[unknown_plan_mask, "subscriber_id"]:
        rejected.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})
    df = df[~(missing_plan_mask | unknown_plan_mask)].copy()

    # 6. Numeric conversion and range checks
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    df["total_billed_inr"] = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="coerce").astype(int)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").astype(int)

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # 7. Impute and add *_imputed flags
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median()).astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median()).astype(int)
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # 8. signup_date
    parsed_date = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_date.isna()
    df["signup_date"] = parsed_date.dt.strftime("%Y-%m-%d").fillna("")

    # 9. billing_mismatch on non-imputed tenure & charges
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = False
    df.loc[neither_imputed, "billing_mismatch"] = (
        df.loc[neither_imputed, "total_billed_inr"] !=
        df.loc[neither_imputed, "tenure_months"] * df.loc[neither_imputed, "monthly_charges_inr"]
    )

    # 10. Sort by subscriber_id, select exact 19 columns
    out_cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
        "tenure_months_imputed", "monthly_charges_inr_imputed",
        "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
    ]
    df = df.sort_values("subscriber_id").reset_index(drop=True)[out_cols]

    stats = {
        "exact_duplicates_dropped": int(exact_dropped),
        "stale_key_duplicates_dropped": int(stale_dropped),
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df, rejected, stats


def clean_all():
    """Run full cleaning for subscribers, tickets, and monthly_usage; return clean_log dict."""
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    subs_df, rejected_subs, stats = clean_subscribers()
    subs_df.to_csv("data/clean/subscribers.csv", index=False)
    valid_subs = set(subs_df["subscriber_id"])

    # Clean tickets
    ticket_rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    t_df = pd.DataFrame(ticket_rows)
    t_df["created_at"] = pd.to_datetime(t_df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    orphan_t = t_df[~t_df["subscriber_id"].isin(valid_subs)]
    rejected_tickets = [
        {"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"}
        for tid in orphan_t["ticket_id"]
    ]
    t_clean = t_df[t_df["subscriber_id"].isin(valid_subs)].sort_values("ticket_id").reset_index(drop=True)
    t_cols = ["ticket_id", "subscriber_id", "created_at", "category", "channel",
              "priority", "city", "agent_id", "resolution_hours", "text"]
    t_clean[t_cols].to_csv("data/clean/tickets.csv", index=False)

    # Clean monthly_usage
    u_df = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    orphan_u = u_df[~u_df["subscriber_id"].isin(valid_subs)]
    rejected_usage = [
        {"entity": "monthly_usage", "record_id": f"{r['subscriber_id']}|{r['month']}", "reason": "orphan_subscriber"}
        for _, r in orphan_u.iterrows()
    ]
    u_clean = u_df[u_df["subscriber_id"].isin(valid_subs)].reset_index(drop=True)
    u_clean.to_csv("data/clean/monthly_usage.csv", index=False)

    all_rejected = rejected_subs + rejected_tickets + rejected_usage
    with open("outputs/rejected_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["entity", "record_id", "reason"])
        w.writeheader()
        w.writerows(all_rejected)

    stats.update({
        "tickets_out": len(t_clean),
        "usage_rows_out": len(u_clean),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
    })
    return stats


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_imputation_experiment(clean_subs_path="data/clean/subscribers.csv",
                              out_path="outputs/imputation_experiment.csv"):
    """Measure MAE of global_mean, global_median, and plan_median on 200 masked charges."""
    df = pd.read_csv(clean_subs_path)
    valid = df[~df["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    sample_idx = set(rng.sample(range(len(valid)), 200))
    is_masked = valid.index.isin(sample_idx)

    train = valid[~is_masked]
    test = valid[is_masked]

    g_mean = train["monthly_charges_inr"].mean()
    g_med = train["monthly_charges_inr"].median()
    p_meds = train.groupby("plan_id")["monthly_charges_inr"].median()

    true_vals = test["monthly_charges_inr"]
    rows = [
        {"strategy": "global_mean", "mae_inr": round(float(np.abs(true_vals - g_mean).mean()), 2)},
        {"strategy": "global_median", "mae_inr": round(float(np.abs(true_vals - g_med).mean()), 2)},
        {"strategy": "plan_median", "mae_inr": round(float(np.abs(true_vals - test["plan_id"].map(p_meds)).mean()), 2)},
    ]
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


def main():
    audit_raw()
    stats = clean_all()
    sha1 = _sha256("data/clean/subscribers.csv")
    clean_all()
    sha2 = _sha256("data/clean/subscribers.csv")
    stats["sha256_run1"] = sha1
    stats["sha256_run2"] = sha2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Wrote outputs/clean_log.json")
    run_validation()
    run_imputation_experiment()


if __name__ == "__main__":
    main()
