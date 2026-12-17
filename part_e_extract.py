"""Part E1: Validated ticket extraction with feedback retries."""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CAT_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts=2):
    """Run up to max_attempts extraction calls with validation feedback."""
    feedback = ""
    total_chars = 0
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            parsed = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(parsed)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}"
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "prompt_chars": total_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    raw_texts = tickets["text"].astype(str).tolist()
    clean_texts = [clean_for_prompt(t) for t in raw_texts]
    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in clean_texts)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({
            "chars_before": chars_before,
            "chars_after": chars_after,
            "reduction_pct": round(100.0 * (chars_before - chars_after) / chars_before, 2),
        }, f, indent=2)

    tradeoff_rows = []
    results_at_2 = None
    for ma in (1, 2, 3):
        res = [extract(tid, txt, max_attempts=ma) for tid, txt in zip(tickets["ticket_id"], clean_texts)]
        accepted = sum(1 for r in res if r["status"] == "accepted")
        rejected = len(res) - accepted
        mean_att = round(sum(r["attempts"] for r in res) / len(res), 4)
        p_chars = sum(r["prompt_chars"] for r in res)
        tradeoff_rows.append({
            "max_attempts": ma,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": mean_att,
            "prompt_chars": p_chars,
        })
        if ma == 2:
            results_at_2 = res

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)

    res2_df = pd.DataFrame(results_at_2)[
        ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
    ]
    res2_df.to_csv("outputs/extraction_results.csv", index=False)

    merged = res2_df.merge(tickets[["ticket_id", "category"]], on="ticket_id")
    acc_df = merged[merged["status"] == "accepted"].copy()
    acc_df["gold_issue"] = acc_df["category"].map(CAT_MAP)
    agreement = float((acc_df["issue_type"] == acc_df["gold_issue"]).mean())
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({
            "accepted": len(acc_df),
            "issue_type_agreement": round(agreement, 4),
        }, f, indent=2)
    print("Wrote Part E1 outputs")


if __name__ == "__main__":
    main()
