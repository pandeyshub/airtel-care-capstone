"""Part A Task 2: Ingest tickets from the paginated, rate-limited MockTicketAPI."""
import json
import os
import time
import requests

from mock_api import MockTicketAPI


def _get_with_retry(api, page, per_page, headers, sleep, stats):
    """Fetch one page with retry logic for 429 and Timeout; fail fast on 400/401."""
    failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            failures += 1
            if failures >= 5:
                raise RuntimeError(f"Page {page} failed after {failures} consecutive timeouts")
            stats["timeouts"] += 1
            wait = 2 ** (failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError(f"API request failed with status {resp.status_code}")

        if resp.status_code == 429:
            failures += 1
            if failures >= 5:
                raise RuntimeError(f"Page {page} failed after {failures} consecutive 429s")
            stats["rate_limited_429"] += 1
            retry_after = resp.headers.get("Retry-After")
            wait = int(retry_after) if retry_after is not None else 2 ** (failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if not resp.ok:
            raise RuntimeError(f"Unexpected HTTP status {resp.status_code}")

        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch all pages of tickets from `api`, handling auth, 429s, timeouts, and dedup."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}
    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }
    raw_rows = []
    page = 1
    while True:
        data = _get_with_retry(api, page, per_page, headers, sleep, stats)
        if not data:
            break
        stats["pages_with_data"] += 1
        raw_rows.extend(data)
        page += 1

    seen = set()
    unique_rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(raw_rows) - len(unique_rows)
    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Probe auth failure once without header through our error handler
    auth_api = MockTicketAPI()
    auth_stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
                  "timeouts": 0, "simulated_wait_seconds": 0}
    auth_status = None
    try:
        _get_with_retry(auth_api, 1, 50, {}, lambda s: None, auth_stats)
    except RuntimeError as exc:
        if "401" in str(exc):
            auth_status = 401
        elif "400" in str(exc):
            auth_status = 400
    auth_retried = auth_stats["api_calls"] > 1

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Wrote outputs/ingest_report.json:", report)


if __name__ == "__main__":
    main()
