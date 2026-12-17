"""Part E5: Churn-aware priority queue and evaluation."""
import json
import os

import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def _queue_churn_rate(q_df, churn_map):
    subs = q_df["subscriber_id"].unique()
    return float(sum(churn_map[s] for s in subs) / len(subs))


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    df = (
        ext.merge(tickets, on="ticket_id", how="inner")
        .merge(scores, on="subscriber_id", how="inner")
    )
    df["urg_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["risk_rank"] = df["risk_band"].map(RISK_ORDER)

    urgency_only = df.sort_values(
        ["urg_rank", "created_at", "ticket_id"], ascending=True
    ).head(25)
    risk_aware = df.sort_values(
        ["urg_rank", "risk_rank", "created_at", "ticket_id"], ascending=True
    ).head(25)

    out_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[out_cols].to_csv("outputs/priority_queue.csv", index=False)

    churn_map = dict(zip(features["subscriber_id"], features["churned"]))
    base_rate = float(features["churned"].mean())
    uo_rate = _queue_churn_rate(urgency_only, churn_map)
    ra_rate = _queue_churn_rate(risk_aware, churn_map)

    eval_out = {
        "base_churn_rate": round(base_rate, 4),
        "urgency_only_distinct_subscribers": int(urgency_only["subscriber_id"].nunique()),
        "urgency_only_churn_rate": round(uo_rate, 4),
        "risk_aware_distinct_subscribers": int(risk_aware["subscriber_id"].nunique()),
        "risk_aware_churn_rate": round(ra_rate, 4),
        "risk_aware_lift": round(ra_rate / base_rate, 4),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)
    print("Wrote Part E5 outputs:", eval_out)


if __name__ == "__main__":
    main()
