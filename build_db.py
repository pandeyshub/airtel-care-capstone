"""Part B Tasks 1 & 2: Build constrained SQLite database data/care.db and test constraints."""
import csv
import os
import sqlite3

import pandas as pd


def build_database(db_path="data/care.db", schema_path="schema.sql"):
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)

    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")

    with open(schema_path, encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    subs_rows = []
    for _, r in subs.iterrows():
        subs_rows.append((
            r["subscriber_id"],
            r["name"],
            r["phone"],
            r["city"],
            r["plan_id"],
            r["contract"],
            int(r["tenure_months"]),
            float(r["monthly_charges_inr"]),
            int(r["support_calls_30d"]),
            1 if r["autopay"] == "Yes" else 0,
            r["signup_date"] if r["signup_date"] != "" else None,
            r["cancellation_reason"] if r["cancellation_reason"] != "" else None,
            int(r["retention_offer_declined"]),
            int(r["churned"]),
        ))
    con.executemany(
        """INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract, tenure_months,
            monthly_charges_inr, support_calls_30d, autopay, signup_date,
            cancellation_reason, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        subs_rows,
    )

    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    ticket_rows = []
    for _, r in tickets.iterrows():
        ticket_rows.append((
            r["ticket_id"],
            r["subscriber_id"],
            r["created_at"],
            r["category"],
            r["channel"],
            r["priority"],
            r["city"],
            r["agent_id"],
            float(r["resolution_hours"]) if r["resolution_hours"] != "" else None,
            r["text"],
        ))
    con.executemany(
        """INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        ticket_rows,
    )

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)
    con.commit()

    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = []
    for tbl in tables:
        n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        counts.append({"table": tbl, "rows": n})
    with open("outputs/db_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["table", "rows"])
        w.writeheader()
        w.writerows(counts)
    print("Wrote outputs/db_counts.csv")

    run_constraint_tests(con)
    con.close()


def run_constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    results = []

    tests = [
        (
            "fk_unknown_plan",
            """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract,
               tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned)
               VALUES ('S9991', 'Test User', '9000000001', 'Delhi', 'P99', 'month-to-month', 12, 500, 0, 1, 0, 0)""",
        ),
        (
            "pk_duplicate",
            """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract,
               tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned)
               VALUES ('S0001', 'Test User', '9000000002', 'Delhi', 'P01', 'month-to-month', 12, 500, 0, 1, 0, 0)""",
        ),
        (
            "unique_phone",
            f"""INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract,
               tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned)
               VALUES ('S9992', 'Test User', '{existing_phone}', 'Delhi', 'P01', 'month-to-month', 12, 500, 0, 1, 0, 0)""",
        ),
        (
            "not_null_name",
            """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract,
               tenure_months, monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned)
               VALUES ('S9993', NULL, '9000000003', 'Delhi', 'P01', 'month-to-month', 12, 500, 0, 1, 0, 0)""",
        ),
        (
            "fk_unknown_subscriber",
            """INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel,
               priority, city, agent_id, resolution_hours, text)
               VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 10.0, 'test')""",
        ),
    ]

    for name, sql in tests:
        con.execute("SAVEPOINT sp_test")
        try:
            con.execute(sql)
            results.append({"test": name, "raised": False, "message": ""})
        except sqlite3.IntegrityError as exc:
            results.append({"test": name, "raised": True, "message": str(exc)})
        finally:
            con.execute("ROLLBACK TO sp_test")
            con.execute("RELEASE sp_test")

    con.execute("SAVEPOINT sp_defaults")
    try:
        con.execute(
            """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract,
               tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned)
               VALUES ('S9994', 'Default User', '9000000004', 'Delhi', 'P01', 'month-to-month', 12, 500, 1, 0, 0)"""
        )
        row = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'"
        ).fetchone()
        results.append({
            "test": "defaults",
            "raised": False,
            "message": f"country={row[0]};support_calls_30d={row[1]}",
        })
    finally:
        con.execute("ROLLBACK TO sp_defaults")
        con.execute("RELEASE sp_defaults")

    with open("outputs/constraint_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["test", "raised", "message"])
        w.writeheader()
        w.writerows(results)
    print("Wrote outputs/constraint_tests.csv")


if __name__ == "__main__":
    build_database()
