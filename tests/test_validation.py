"""Tests for walk-forward out-of-sample validation and its web page."""

from __future__ import annotations

import datetime as dt
import re
import tracemalloc

import pytest
from fastapi.testclient import TestClient

from app.core import (
    DECISION_TIME,
    DataError,
    build_dataset,
    parse_records,
    replay,
    STREAM_DECISION,
)
from app.store import store
from app.validation import MAX_CANDIDATES, walk_forward_validate
from app.web import app

BASE_DAY = dt.date(2026, 1, 5)
CSV_HEADER = "date,published_at,close"

_WEEKDAY_CACHE: dict[int, dt.date] = {0: BASE_DAY}


def weekday(n: int) -> dt.date:
    """The n-th weekday (0-indexed) starting Monday 2026-01-05; cached."""
    if n not in _WEEKDAY_CACHE:
        last = max(_WEEKDAY_CACHE)
        result = _WEEKDAY_CACHE[last]
        moved = last
        while moved < n:
            result += dt.timedelta(days=1)
            if result.weekday() < 5:
                moved += 1
                _WEEKDAY_CACHE[moved] = result
    return _WEEKDAY_CACHE[n]


def day(n: int) -> str:
    return weekday(n).isoformat()


def csv_text(rows) -> str:
    lines = [CSV_HEADER]
    for date, published, close in rows:
        lines.append(f"{date},{published},{close}")
    return "\n".join(lines) + "\n"


def dataset_from(rows):
    return build_dataset(parse_records(csv_text(rows)))


def close_only(n: int, close: int, at: str = "16:05:00"):
    return (day(n), f"{day(n)} {at}", close)


def build_series(closes, late=None, blackout=()):
    """One 16:05 revision per day, optional late revisions and blackout days.

    Blackout days publish their only revision on the next trading day at
    09:00, i.e. after their own and any earlier 16:30 cut-off.
    """
    rows = []
    blackout = set(blackout)
    for i, close in enumerate(closes):
        if i in blackout:
            publish_day = min(i + 1, len(closes) - 1)
            rows.append((day(i), f"{day(publish_day)} 09:00:00", close))
            continue
        rows.append(close_only(i, close))
        for published, late_close in (late or {}).get(i, []):
            rows.append((day(i), f"{day(i)} {published}", late_close))
    return dataset_from(rows)


def reference_positions(dataset, window: int) -> list[bool]:
    """Independent point-in-time reference using Dataset.resolve directly."""
    positions: list[bool] = []
    current = False
    days = dataset.days
    for i, d in enumerate(days):
        cutoff = dt.datetime.combine(d, DECISION_TIME)
        quote = dataset.resolve(d, cutoff)
        previous = days[max(0, i - window):i]
        prior_quotes = [dataset.resolve(p, cutoff) for p in previous]
        if quote is None or len(previous) != window or any(
            q is None for q in prior_quotes
        ):
            positions.append(current)
        else:
            current = quote.close > sum(q.close for q in prior_quotes) / window
            positions.append(current)
    return positions


# --------------------------------------------------------------------------
# Parameter validation
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "candidates,m,k,fragment",
    [
        ([], 5, 5, "至少填写 1 个"),
        ([1] * (MAX_CANDIDATES + 1), 5, 5, "最多"),
        ([1, 1], 5, 5, "重复"),
        ([0], 5, 5, "1 到"),
        ([501], 5, 5, "1 到"),
        (["x"], 5, 5, "整数"),
        ([True], 5, 5, "整数"),
        ([2], 0, 5, "正整数"),
        ([2], -1, 5, "正整数"),
        ([2], 5, 0, "正整数"),
        ([2], "5", 5, "正整数"),
    ],
)
def test_param_validation(candidates, m, k, fragment):
    ds = build_series([100 + i for i in range(30)])
    with pytest.raises(DataError) as exc:
        walk_forward_validate(ds, candidates, m, k)
    assert fragment in str(exc.value)


def test_candidates_are_sorted_in_result():
    ds = build_series([100 + i for i in range(30)])
    result = walk_forward_validate(ds, [10, 2, 5], 5, 5)
    assert result.candidates == (2, 5, 10)


# --------------------------------------------------------------------------
# Segmentation and scoring
# --------------------------------------------------------------------------

def test_segmentation_starts_at_day_m_and_last_segment_is_short():
    ds = build_series([100 + i for i in range(11)])
    result = walk_forward_validate(ds, [1, 2, 3], 3, 2)
    # Eligible days 0..9; validation days 3..9 -> groups [3,4][5,6][7,8][9].
    assert result.segment_count == 4
    assert [s.day_count for s in result.segments] == [2, 2, 2, 1]
    assert result.segments[0].start_date == ds.days[3]
    assert result.segments[-1].end_date == ds.days[9]
    assert result.eligible_days == 10


def test_no_segments_when_m_covers_history():
    ds = build_series([100 + i for i in range(6)])
    result = walk_forward_validate(ds, [1], 10, 2)
    assert result.segment_count == 0
    assert result.segments == []


def test_training_score_uses_only_m_preceding_days_and_pit_prices():
    # Monotone rise: every adjacent pair rises.
    ds = build_series([100 + i for i in range(11)])
    result = walk_forward_validate(ds, [1, 2, 3], 3, 2)
    first = result.segments[0]
    # Training pairs (0,1),(1,2),(2,3). N=1 holds on days 1,2 -> 2 hits;
    # N=2 holds only on day 2 -> 1 hit; N=3 never holds in training -> 0.
    assert [(c.window, c.hits, c.samples) for c in first.training] == [
        (1, 2, 3),
        (2, 1, 3),
        (3, 0, 3),
    ]
    assert first.selected_window == 1
    assert (first.training_hits, first.training_samples) == (2, 3)
    # Validation on days 3,4: N=1 holds, final closes rise -> 2/2.
    assert (first.validation_hits, first.validation_samples) == (2, 2)


def test_tie_chooses_smaller_window():
    ds = build_series([100] * 12)
    result = walk_forward_validate(ds, [5, 1, 3], 4, 3)
    for segment in result.segments:
        assert segment.selected_window == 1
        assert all(c.hits == c.samples for c in segment.training)


def test_validation_uses_final_close_even_with_late_revision():
    # Day 4 is revised down after 16:30. The 16:30 position on day 3 stays
    # long; validation still scores against the revised final close.
    ds = build_series(
        [100, 101, 102, 103, 60, 61],
        late={4: [("18:00", 60)]},
    )
    result = walk_forward_validate(ds, [1], 3, 5)
    segment = result.segments[0]
    # Validation days 3,4. Day 3 prediction: long; final 103 -> final day4
    # 60 means a fall -> miss. Day 4: 16:30 quote still 104? No: the late
    # revision is day 4's own, so day 4 16:30 quote is the 16:05 value.
    final_pairs = [
        (103, 60, False),  # fall -> long position misses
        (60, 61, True),
    ]
    assert segment.validation_samples == 2
    # Recompute directly to lock the rule rather than hard-coding positions.
    positions = reference_positions(ds, 1)
    expected_hits = sum(
        1
        for (i, (_, _, rose)) in zip(
            range(3, 5), final_pairs
        )
        if positions[i] == rose
    )
    assert segment.validation_hits == expected_hits
    assert segment.validation_hits == 0


def test_none_resolved_final_close_skips_leg():
    # A quote-less day that still appears in the day list (a hand-built
    # Dataset) must skip both adjacent validation predictions, because the
    # rule is "resolve() returning None skips the leg", not calendar gaps.
    from app.core import Dataset, Record

    days = [weekday(i) for i in range(8)]
    revisions = {}
    for i, d in enumerate(days):
        if i == 5:
            continue
        revisions[d] = [
            Record(
                date=d,
                published_at=dt.datetime.combine(d, dt.time(16, 5)),
                close=100 + i,
                seq=i,
            )
        ]
    dataset = Dataset(days=days, revisions=revisions)
    result = walk_forward_validate(dataset, [1], 3, 5)
    segment = result.segments[0]
    # Eligible validation days are 3,4,5,6 (K=5 group truncated). Legs
    # touching quote-less day 5 (predictions made on days 4 and 5) skip.
    assert segment.day_count == 4
    assert segment.skipped_predictions == 2
    assert segment.validation_samples == 2


def test_missing_final_close_on_last_day_skips_final_leg():
    # A late-only revision still resolves in the final stream, so it scores;
    # a genuinely quote-less final day skips the last prediction.
    from app.core import Dataset, Record

    days = [weekday(i) for i in range(6)]
    revisions = {}
    for i, d in enumerate(days):
        if i == 5:  # quote-less last trading day
            continue
        revisions[d] = [
            Record(
                date=d,
                published_at=dt.datetime.combine(d, dt.time(16, 5)),
                close=100 + i,
                seq=i,
            )
        ]
    dataset = Dataset(days=days, revisions=revisions)
    result = walk_forward_validate(dataset, [1], 3, 5)
    segment = result.segments[0]
    # Validation eligible days 3,4; day 4's leg needs day 5's final close.
    assert segment.day_count == 2
    assert segment.skipped_predictions == 1
    assert segment.validation_samples == 1


def test_segment_skipped_when_training_samples_all_missing():
    # Days 0..3 only publish on day 4 morning; the first segment starts on
    # day 3 and its M=3 training window resolves no prices.
    rows = []
    for i, close in enumerate([100, 101, 102, 103, 104, 105, 106]):
        if i <= 3:
            rows.append((day(i), f"{day(4)} 09:00:00", close))
        else:
            rows.append(close_only(i, close))
    ds = dataset_from(rows)
    result = walk_forward_validate(ds, [1, 2], 3, 2)
    first = result.segments[0]
    assert first.skipped is True
    assert first.selected_window is None
    assert all(c.samples == 0 for c in first.training)
    assert first.validation_samples == 0
    assert first.skipped_predictions == first.eligible_count
    assert result.skipped_count == 1
    # The next segment trains at day 5's cut-off, by which time the delayed
    # revisions are visible, so it must select normally.
    assert result.segments[1].skipped is False
    assert result.segments[1].selected_window is not None


def test_cross_segment_parameter_switch_and_fixed_within_segment():
    # Regime change at day 12: steady rise up to day 11, then a zig-zag.
    rising = [100 + 2 * i for i in range(12)]
    zigzag = [rising[-1]]
    for i in range(12):
        zigzag.append(zigzag[-1] + (4 if i % 2 == 0 else -3))
    ds = build_series(rising + zigzag[1:])
    result = walk_forward_validate(ds, [1, 3, 6], 6, 6)
    chosen = [s.selected_window for s in result.segments if not s.skipped]
    assert len(set(chosen)) >= 2  # different regimes pick different Ns
    # The selected N stays fixed inside each segment: validation must match
    # a recomputation using that single N for every day in the segment.
    final = [ds.resolve(d, None) for d in ds.days]
    positions = {n: reference_positions(ds, n) for n in (1, 3, 6)}
    for segment in result.segments:
        if segment.skipped:
            continue
        i0 = ds.days.index(segment.start_date)
        i1 = ds.days.index(segment.end_date)
        hits = samples = 0
        for i in range(i0, i1 + 1):
            if final[i] is None or final[i + 1] is None:
                continue
            samples += 1
            if positions[segment.selected_window][i] == (
                final[i + 1].close > final[i].close
            ):
                hits += 1
        assert (hits, samples) == (
            segment.validation_hits,
            segment.validation_samples,
        )


def test_late_revision_feeds_training_only_from_next_segment():
    # Day 2's revision is published on day 3 at 09:00. The segment starting
    # on day 3 (M=3) sees it during training; earlier cut-offs do not.
    ds = build_series([100, 100, 90, 140, 141, 142], blackout={2})
    result = walk_forward_validate(ds, [1, 2], 3, 2)
    first = result.segments[0]
    cutoff = dt.datetime.combine(first.start_date, DECISION_TIME)
    # Training pairs (0,1),(1,2),(2,3); day 2's price is now visible.
    for j in (0, 1, 2):
        assert ds.resolve(ds.days[j], cutoff) is not None
        assert ds.resolve(ds.days[j + 1], cutoff) is not None
    assert first.training_samples == 3
    assert not first.skipped


# --------------------------------------------------------------------------
# Equivalence with the existing replay decision stream
# --------------------------------------------------------------------------

def test_sweep_positions_match_replay_on_random_late_data():
    import random

    rng = random.Random(20261204)
    windows = [1, 2, 3, 5, 8]
    for _ in range(30):
        total = rng.randint(2, 60)
        rows = []
        for i in range(total):
            roll = rng.random()
            if roll < 0.08:
                continue  # missing day
            close = rng.randint(50, 200)
            kind = rng.random()
            if kind < 0.6:
                rows.append(close_only(i, close))
                if rng.random() < 0.3:
                    rows.append(
                        (
                            day(i),
                            f"{day(i)} 18:00:00",
                            close + rng.choice([-20, 5, 20]),
                        )
                    )
            elif kind < 0.85:
                rows.append((day(i), f"{day(i)} 17:30:00", close))
            elif i + 1 < total:
                rows.append((day(i), f"{day(i + 1)} 09:00:00", close))
            else:
                rows.append(close_only(i, close))
        ds = dataset_from(rows)
        result = walk_forward_validate(ds, windows, max(1, total // 3), 2)
        positions = {n: reference_positions(ds, n) for n in windows}
        for n in windows:
            assert positions[n] == replay(ds, n, STREAM_DECISION).positions
        final = [ds.resolve(d, None) for d in ds.days]
        for segment in result.segments:
            if segment.skipped:
                continue
            i0 = ds.days.index(segment.start_date)
            i1 = ds.days.index(segment.end_date)
            hits = samples = 0
            for i in range(i0, i1 + 1):
                if final[i] is None or final[i + 1] is None:
                    continue
                samples += 1
                if positions[segment.selected_window][i] == (
                    final[i + 1].close > final[i].close
                ):
                    hits += 1
            assert (hits, samples) == (
                segment.validation_hits,
                segment.validation_samples,
            )


# --------------------------------------------------------------------------
# Long-market scale: 12,000 trading days
# --------------------------------------------------------------------------

def test_twelve_thousand_days_scale_and_memory():
    import random

    rng = random.Random(99)
    total = 12_000
    rows = []
    price = 100
    for i in range(total):
        price += rng.choice([-2, -1, 0, 1, 1, 2])
        rows.append(close_only(i, max(1, price)))
        if rng.random() < 0.02:
            rows.append(
                (day(i), f"{day(i)} 18:00:00", max(1, price + rng.choice([-3, 3])))
            )
    ds = dataset_from(rows)

    tracemalloc.start()
    result = walk_forward_validate(ds, [5, 10, 20, 60, 120], 250, 60)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert result.segment_count > 100
    assert sum(s.day_count for s in result.segments) == total - 1 - 250
    # Extra allocations must stay well under the linear budget; the bound is
    # deliberately generous but rules out accidental O(T^2) structures.
    assert peak < 200 * 1024 * 1024


# --------------------------------------------------------------------------
# Web page
# --------------------------------------------------------------------------

@pytest.fixture()
def client():
    store.clear()
    return TestClient(app)


def _load_demo(client) -> str:
    response = client.post("/load-demo", follow_redirects=False)
    assert response.status_code == 303
    match = re.search(r"/session/([^/]+)/validation", response.headers["location"])
    assert match
    return match.group(1)


def test_demo_index_button_and_redirect(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "合成演示行情" in page.text
    sid = _load_demo(client)
    page = client.get(
        f"/session/{sid}/validation",
        params={"candidates": "2,5,10,20", "m": 10, "k": 10},
    )
    assert page.status_code == 200
    assert "样本外滚动验证" in page.text
    assert "逐段结果" in page.text
    assert "本段跳过" in page.text  # demo blackout produces a skipped segment
    assert "入选" in page.text


def test_validation_page_reports_bad_params_inline(client):
    sid = _load_demo(client)
    page = client.get(
        f"/session/{sid}/validation",
        params={"candidates": "1,1,9", "m": 10, "k": 10},
    )
    assert page.status_code == 200
    assert "候选 N 不能重复" in page.text

    page = client.get(
        f"/session/{sid}/validation",
        params={"candidates": "2", "m": 0, "k": 10},
    )
    assert "训练天数 M 必须为正整数" in page.text

    page = client.get(
        f"/session/{sid}/validation",
        params={"candidates": "1,2,3,4,5,6,7,8,9", "m": 10, "k": 10},
    )
    assert f"候选 N 最多 {MAX_CANDIDATES} 个" in page.text


def test_validation_page_empty_when_m_too_large(client):
    sid = _load_demo(client)
    page = client.get(
        f"/session/{sid}/validation",
        params={"candidates": "5", "m": 10_000, "k": 10},
    )
    assert page.status_code == 200
    assert "没有验证段" in page.text


def test_validation_unknown_session_is_404(client):
    response = client.get("/session/nope/validation")
    assert response.status_code == 404


def test_replay_page_links_to_validation(client):
    response = client.post("/load-demo", follow_redirects=False)
    sid = re.search(r"/session/([^/]+)/", response.headers["location"]).group(1)
    page = client.get(f"/session/{sid}/replay", params={"window": 5})
    assert "/validation" in page.text
    assert "样本外滚动验证" in page.text
