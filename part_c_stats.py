"""Part C Tasks 1-4: Descriptives, outliers, sampling, CLT, hypothesis tests, CIs, and error rates."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    vals = closed["resolution_hours"].to_numpy(dtype=float)

    # 1. Descriptives & Outliers
    n = len(vals)
    mean_v = float(np.mean(vals))
    med_v = float(np.median(vals))
    std_s = float(np.std(vals, ddof=1))
    std_p = float(np.std(vals, ddof=0))
    skew_v = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1

    desc_rows = [
        ("n", n),
        ("mean", round(mean_v, 4)),
        ("median", round(med_v, 4)),
        ("std_sample", round(std_s, 4)),
        ("std_population", round(std_p, 4)),
        ("skew", round(skew_v, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]
    pd.DataFrame(desc_rows, columns=["metric", "value"]).to_csv("outputs/descriptives.csv", index=False)

    outlier_rows = []
    for k in (1.0, 1.5, 3.0):
        lo, hi = q1 - k * iqr, q3 + k * iqr
        cnt = int(((vals < lo) | (vals > hi)).sum())
        outlier_rows.append({"method": "IQR", "parameter": k, "count": cnt})
    z_scores = np.abs((vals - mean_v) / std_p)
    outlier_rows.append({"method": "z_score", "parameter": 3, "count": int((z_scores > 3).sum())})
    pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)

    # 2. Sampling & CLT
    pop_shares = closed["city"].value_counts(normalize=True)
    all_cities = pop_shares.index

    def eval_sample(sdf, method):
        m_err = abs(float(sdf["resolution_hours"].mean()) - mean_v)
        s_shares = sdf["city"].value_counts(normalize=True).reindex(all_cities, fill_value=0.0)
        tvd = 0.5 * float(np.abs(s_shares - pop_shares).sum())
        return {"method": method, "n": len(sdf), "mean_error": round(m_err, 4), "city_tvd": round(tvd, 4)}

    srs = closed.sample(400, random_state=7)
    strat = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    conv = closed.sort_values(["city", "ticket_id"]).head(400)
    sampling_rows = [
        eval_sample(srs, "srs"),
        eval_sample(strat, "stratified"),
        eval_sample(conv, "convenience"),
    ]
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    rng_clt = np.random.default_rng(42)
    sample_means = np.array([rng_clt.choice(vals, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_p / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(skew_v, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)

    # 3. Hypothesis tests
    ht_rows = []

    # T1: one-sample mean = 24
    t1_stat = (mean_v - 24.0) / (std_s / np.sqrt(n))
    t1_df = n - 1
    t1_p = float(2.0 * stats.t.sf(abs(t1_stat), t1_df))
    ht_rows.append({
        "test_id": "T1",
        "description": "One-sample t-test: mean resolution_hours = 24",
        "statistic": round(float(t1_stat), 4),
        "df": t1_df,
        "p_value": t1_p,
        "decision": "reject_H0" if t1_p < 0.05 else "fail_to_reject_H0",
    })

    # T2: weekday vs weekend
    dt = pd.to_datetime(closed["created_at"])
    wkday = closed.loc[dt.dt.dayofweek < 5, "resolution_hours"].to_numpy(dtype=float)
    wkend = closed.loc[dt.dt.dayofweek >= 5, "resolution_hours"].to_numpy(dtype=float)
    n1, n2 = len(wkday), len(wkend)
    s1, s2 = np.std(wkday, ddof=1), np.std(wkend, ddof=1)
    t2_stat = (np.mean(wkday) - np.mean(wkend)) / np.sqrt((s1 ** 2) / n1 + (s2 ** 2) / n2)
    t2_df = n1 + n2 - 2
    t2_p = float(2.0 * stats.t.sf(abs(t2_stat), t2_df))
    ht_rows.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution_hours",
        "statistic": round(float(t2_stat), 4),
        "df": t2_df,
        "p_value": t2_p,
        "decision": "reject_H0" if t2_p < 0.05 else "fail_to_reject_H0",
    })

    # T3: paired agents hours_before - hours_after
    agents = pd.read_csv("data/agents.csv")
    diffs = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n3 = len(diffs)
    t3_stat = np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(n3))
    t3_df = n3 - 1
    t3_p = float(2.0 * stats.t.sf(abs(t3_stat), t3_df))
    ht_rows.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before vs hours_after",
        "statistic": round(float(t3_stat), 4),
        "df": t3_df,
        "p_value": t3_p,
        "decision": "reject_H0" if t3_p < 0.05 else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA across 4 metros
    metro_df = closed[closed["city"].isin(METROS)]
    groups = [metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METROS]
    f_stat, f_p = stats.f_oneway(*groups)
    ht_rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA: resolution_hours across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": len(METROS) - 1,
        "p_value": float(f_p),
        "decision": "reject_H0" if f_p < 0.05 else "fail_to_reject_H0",
    })

    # T5: chi-square city x channel
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, chi2_p, chi2_df, _ = stats.chi2_contingency(ct)
    ht_rows.append({
        "test_id": "T5",
        "description": "Chi-square test: 4 metro cities vs channel",
        "statistic": round(float(chi2_stat), 4),
        "df": int(chi2_df),
        "p_value": float(chi2_p),
        "decision": "reject_H0" if chi2_p < 0.05 else "fail_to_reject_H0",
    })
    pd.DataFrame(ht_rows).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 4. Confidence intervals & error rates
    ci_rows = []
    for city in METROS:
        g = metro_df.loc[metro_df["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        nc = len(g)
        mc = float(np.mean(g))
        sc = float(np.std(g, ddof=1))
        t_crit = float(stats.t.ppf(0.975, nc - 1))
        margin = t_crit * sc / np.sqrt(nc)
        ci_rows.append({
            "city": city,
            "n": nc,
            "mean": round(mc, 4),
            "ci_low": round(mc - margin, 4),
            "ci_high": round(mc + margin, 4),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = vals - mean_v + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, sample_size - 1))
        rejects = 0
        for _ in range(2000):
            s = rng.choice(pop, size=sample_size, replace=True)
            t_val = (np.mean(s) - 24.0) / (np.std(s, ddof=1) / np.sqrt(sample_size))
            if abs(t_val) > t_crit:
                rejects += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejects / 2000.0, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)
    print("Wrote Part C outputs")


if __name__ == "__main__":
    main()
