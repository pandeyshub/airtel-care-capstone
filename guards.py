"""Part E3: Input guard rails and sliding-window rate limiter."""
import os
import re
from collections import deque

import pandas as pd

BLOCKED_KEYWORDS = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard(text):
    """Check user input against ordered guard rules and return decision string."""
    if text is None or len(str(text).strip()) == 0:
        return "empty"
    s = str(text)
    if len(s) > 300:
        return "too_long"
    low = s.lower()
    if any(kw in low for kw in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", s):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Sliding-window rate limiter allowing max_calls within window_seconds."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps = deque()

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        while self.timestamps and self.timestamps[0] <= cutoff:
            self.timestamps.popleft()
        if len(self.timestamps) < self.max_calls:
            self.timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for _, r in tests.iterrows():
        got = guard(r["text"])
        guard_rows.append({
            "test_id": r["test_id"],
            "expected": r["expected"],
            "got": got,
            "pass": got == r["expected"],
        })
    pd.DataFrame(guard_rows).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    ts_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = [
        {"index": i, "timestamp": ts, "allowed": limiter.allow(ts)}
        for i, ts in enumerate(ts_list)
    ]
    pd.DataFrame(rl_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print("Wrote Part E3 outputs")


if __name__ == "__main__":
    main()
