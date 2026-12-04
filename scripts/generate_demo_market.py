"""Generate a deterministic synthetic market for out-of-sample demos.

The output is a point-in-time revision CSV (same schema as the app's other
fixtures) deliberately containing every phenomenon the validation page has
to handle:

* several regimes (smooth uptrend, choppy zig-zag, downtrend then recovery)
  so different candidate windows win in different segments -- the selected
  N changes across segment boundaries;
* a multi-day publication blackout: one block of trading days only releases
  its first revision after the next segment's 16:30 cut-off, so that
  segment's training samples are all missing and the segment is skipped;
* post-16:30 revisions on a handful of days, exercising the point-in-time
  visibility rule used by both the replay and the validation pages.

Run from the repository root::

    python3 scripts/generate_demo_market.py

The file is regenerated in place from a fixed seed, so the committed CSV is
reproducible byte-for-byte.
"""

from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "app" / "data" / "demo_market.csv"

TRADING_DAYS = 180
SEED = 20261204
# Days 30..41 publish nothing before day 42's 16:30 decision; their first
# revisions appear on day 42 at 09:00. With M=10, K=10 the segment starting
# on day 40 trains on days 30..39 and therefore has no resolvable sample.
BLACKOUT = range(30, 42)
BLACKOUT_PUBLISH_DAY = 42
LATE_REVISION_DAYS = (12, 24, 63, 95, 121, 150, 168)


def trading_days(count: int) -> list[dt.date]:
    days: list[dt.date] = []
    cursor = dt.date(2026, 1, 5)
    while len(days) < count:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += dt.timedelta(days=1)
    return days


def regime_for(index: int) -> int:
    """0 = smooth trend, 1 = choppy zig-zag, 2 = decline then recovery."""
    return (index // 45) % 3


def synthetic_closes(count: int) -> list[int]:
    rng = random.Random(SEED)
    closes: list[int] = []
    price = 100.0
    zig = 1
    for i in range(count):
        regime = regime_for(i)
        if regime == 0:
            drift = rng.choice([1, 1, 1, 2, 0, -1])
        elif regime == 1:
            zig = -zig
            drift = zig * rng.choice([2, 3, 4]) + rng.choice([-1, 0, 1])
        else:
            phase = i % 45
            drift = -2 if phase < 22 else rng.choice([2, 3, 4])
        price = max(5.0, price + drift)
        closes.append(int(round(price)))
    return closes


def main() -> int:
    days = trading_days(TRADING_DAYS)
    closes = synthetic_closes(TRADING_DAYS)
    lines = ["date,published_at,close"]

    for i, day in enumerate(days):
        close = closes[i]
        if i in BLACKOUT:
            # First (and only) revision appears on a later morning, i.e.
            # after the blackout segment's own 16:30 cut-off.
            published_day = days[BLACKOUT_PUBLISH_DAY]
            lines.append(
                f"{day.isoformat()},{published_day.isoformat()} 09:00:00,{close}"
            )
            continue

        lines.append(f"{day.isoformat()},{day.isoformat()} 16:05:00,{close}")
        if i in LATE_REVISION_DAYS:
            revised = close + (3 if i % 2 == 0 else -3)
            lines.append(
                f"{day.isoformat()},{day.isoformat()} 18:00:00,{revised}"
            )

    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT} ({TRADING_DAYS} trading days, {len(lines) - 1} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
