"""Part A Task 3: Schema definition and record validator."""
import csv
import os
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def safe_int(val):
    """Convert value to int without raising; returns (ok, parsed)."""
    try:
        return True, int(str(val).strip())
    except (ValueError, TypeError):
        return False, None


def safe_float(val):
    """Convert value to float without raising; returns (ok, parsed)."""
    try:
        return True, float(str(val).strip())
    except (ValueError, TypeError):
        return False, None


def _is_missing(val):
    if val is None:
        return True
    return str(val).strip() in MISSING_TOKENS


def validate_record(record, schema):
    """Validate one record dict against schema without normalising values."""
    violations = []
    for field, rules in schema.items():
        val = record.get(field, "")
        if _is_missing(val):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        ftype = rules.get("type", "str")
        parsed = val
        if ftype == "int":
            ok, parsed = safe_int(val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif ftype == "float":
            ok, parsed = safe_float(val)
            if not ok:
                violations.append((field, "type"))
                continue

        if "min" in rules and parsed < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and parsed > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and val not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def run_validation(raw_path="data/raw_subscribers.csv", clean_path="data/clean/subscribers.csv",
                   out_path="outputs/validation_report.csv"):
    """Validate raw and clean subscriber CSVs and write outputs/validation_report.csv."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = []
    for stage, path in [("raw", raw_path), ("clean", clean_path)]:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        counts = Counter()
        rows_with_any = 0
        for rec in df.to_dict(orient="records"):
            v = validate_record(rec, SCHEMA)
            if v:
                rows_with_any += 1
                for field, rule in v:
                    counts[(field, rule)] += 1
        for (field, rule), n in sorted(counts.items()):
            rows.append({"stage": stage, "field": field, "rule": rule, "violations": n})
        rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "field", "rule", "violations"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    run_validation()
