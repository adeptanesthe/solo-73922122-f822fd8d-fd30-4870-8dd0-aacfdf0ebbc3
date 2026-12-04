"""Walk-forward out-of-sample validation for moving-average windows.

The researcher supplies up to eight candidate windows ``N``, a training
length ``M`` and a validation segment length ``K`` (all positive integers).

Timeline
--------
Trading days are indexed 0..T-1 in calendar order. Validation starts at
trading day ``M`` (i.e. the (M+1)-th trading day). Every trading day that
has a next trading day is an *eligible* day: its 16:30 position predicts
whether the close rises on the next trading day. Eligible days are tiled
consecutively into groups of ``K``; the last group may be shorter.

At 16:30 of a segment's first day a window is chosen:

* only the ``M`` trading days immediately before that day may be used as
  training samples;
* each candidate N keeps the same 16:30 position series it would have held
  from the first market day (the series is never reset);
* a training sample compares two adjacent closes using the latest revision
  of each close that was *published by that 16:30 moment*. If either price
  is not yet available the sample is skipped for every candidate;
* the candidate with the most training hits wins, ties broken by the
  smaller N. When no training sample can resolve any price, the segment is
  marked skipped and carries no validation score.

The selected N is then held fixed for the whole segment. Validation
predictions use its 16:30 positions, but hits are scored against final
(hindsight) closes; again a missing final close on either leg skips that
prediction.

Complexity
----------
One sweep over trading days plus the revision stream (ordered by
publication time) gives every candidate's decision positions. A revision
of a day that currently sits inside a candidate's window is reconciled
into that candidate's rolling sum, so the positions match the point-in-time
semantics of :func:`app.core.replay` exactly. Time cost is O(T*C + R*C)
with T trading days, R revisions and C candidates. Extra memory is
O(R + T*C): the flat position/score arrays per candidate and the single
sweep copy of the revisions; nothing grows with ``M`` or ``K``, which
keeps 12,000 trading days comfortably in memory.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from .core import (
    DECISION_TIME,
    MAX_WINDOW,
    DataError,
    Dataset,
    Record,
)

MAX_CANDIDATES = 8


@dataclass(frozen=True)
class CandidateScore:
    """One candidate's training score inside one segment."""

    window: int
    hits: int
    samples: int


@dataclass
class SegmentResult:
    """A single out-of-sample segment."""

    index: int
    start_date: dt.date
    end_date: dt.date
    day_count: int
    eligible_count: int
    skipped: bool
    selected_window: int | None
    training: list[CandidateScore] = field(default_factory=list)
    training_hits: int = 0
    training_samples: int = 0
    validation_hits: int = 0
    validation_samples: int = 0
    skipped_predictions: int = 0


@dataclass
class ValidationResult:
    candidates: tuple[int, ...]
    train_days: int
    segment_days: int
    eligible_days: int
    segment_count: int
    skipped_count: int
    total_training_hits: int
    total_training_samples: int
    total_validation_hits: int
    total_validation_samples: int
    total_skipped_predictions: int
    segments: list[SegmentResult] = field(default_factory=list)


def _validate_params(
    candidates: list[int], train_days: int, segment_days: int
) -> tuple[tuple[int, ...], int, int]:
    if isinstance(train_days, bool) or not isinstance(train_days, int):
        raise DataError("训练天数 M 必须为正整数")
    if train_days < 1:
        raise DataError("训练天数 M 必须为正整数")
    if isinstance(segment_days, bool) or not isinstance(segment_days, int):
        raise DataError("验证段长 K 必须为正整数")
    if segment_days < 1:
        raise DataError("验证段长 K 必须为正整数")
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise DataError("至少填写 1 个候选均线天数 N")
    if len(candidates) > MAX_CANDIDATES:
        raise DataError(f"候选 N 最多 {MAX_CANDIDATES} 个")

    normalized: list[int] = []
    for raw in candidates:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise DataError("候选均线天数 N 必须为整数")
        if raw < 1 or raw > MAX_WINDOW:
            raise DataError(f"候选均线天数 N 必须在 1 到 {MAX_WINDOW} 之间")
        if raw in normalized:
            raise DataError(f"候选 N 重复：{raw}")
        normalized.append(raw)
    ordered = tuple(sorted(normalized))
    return ordered, train_days, segment_days


def walk_forward_validate(
    dataset: Dataset,
    candidates: list[int] | tuple[int, ...],
    train_days: int,
    segment_days: int,
) -> ValidationResult:
    """Run the walk-forward out-of-sample validation.

    See the module docstring for the full rule book. ``candidates`` need not
    be sorted; the result keeps them in ascending order so tie-breaking
    towards the smaller N is explicit.
    """
    windows, m_days, k_days = _validate_params(
        list(candidates), train_days, segment_days
    )
    days = dataset.days
    total = len(days)
    width = len(windows)

    # Final closes, resolved once: validation scoring uses hindsight prices.
    final_close: list[int | None] = [None] * total
    for i, day in enumerate(days):
        quote = dataset.resolve(day, None)
        if quote is not None:
            final_close[i] = quote.close

    # The revision stream in publication order; applied lazily during the
    # sweep so each visible slot holds the latest published revision only.
    events: list[Record] = sorted(
        (record for rows in dataset.revisions.values() for record in rows),
        key=lambda r: (r.published_at, r.seq),
    )

    visible: list[int | None] = [None] * total
    day_index = {day: i for i, day in enumerate(days)}

    # Per-candidate rolling state over the decision (16:30) stream.
    rolling_sum = [0] * width
    missing_in_window = [0] * width
    positions: list[list[bool]] = [[False] * total for _ in windows]

    # Eligible days (a day with a next trading day). The first M eligible
    # days are pre-validation history; groups start at eligible position M,
    # so the segment id of day i (i >= M, i < T-1) is (i - M) // K.
    segment_of_day: dict[int, int] = {}
    for day_idx in range(min(m_days, total - 1), total - 1):
        segment_of_day[day_idx] = (day_idx - m_days) // k_days

    segment_count = (
        max(segment_of_day.values()) + 1 if segment_of_day else 0
    )
    training_hits = [[0] * segment_count for _ in windows]
    training_samples = [[0] * segment_count for _ in windows]

    result = ValidationResult(
        candidates=windows,
        train_days=m_days,
        segment_days=k_days,
        eligible_days=max(0, total - 1),
        segment_count=segment_count,
        skipped_count=0,
        total_training_hits=0,
        total_training_samples=0,
        total_validation_hits=0,
        total_validation_samples=0,
        total_skipped_predictions=0,
    )

    current: SegmentResult | None = None
    event_cursor = 0

    def close_segment(segment: SegmentResult | None) -> None:
        if segment is None:
            return
        segment.eligible_count = segment.day_count
        if segment.skipped:
            segment.skipped_predictions = segment.eligible_count
            result.skipped_count += 1
            result.total_skipped_predictions += segment.eligible_count
        else:
            result.total_training_hits += segment.training_hits
            result.total_training_samples += segment.training_samples
            result.total_validation_hits += segment.validation_hits
            result.total_validation_samples += segment.validation_samples
            result.total_skipped_predictions += segment.skipped_predictions
        result.segments.append(segment)

    def reconcile(event_day_index: int, old: int | None, new: int) -> None:
        """A revision changed a visible price; update windows containing it.

        Events run before the roll, so the live window is the *old* one:
        days [i-1-window, i-2]. The entering day (i-1) is deliberately
        excluded -- the roll below reads its updated price directly -- and
        the leaving day is included so the roll subtracts the revised sum.
        """
        for c, window in enumerate(windows):
            lower = i - 1 - window
            upper = i - 2
            if lower <= event_day_index <= upper:
                if old is None:
                    missing_in_window[c] -= 1
                else:
                    rolling_sum[c] -= old
                rolling_sum[c] += new

    for i, day in enumerate(days):
        cutoff = dt.datetime.combine(day, DECISION_TIME)

        # 1. Apply every revision visible at today's 16:30 cut-off. Events
        #    targeting days still inside a rolling window are reconciled.
        while (
            event_cursor < len(events)
            and events[event_cursor].published_at <= cutoff
        ):
            event = events[event_cursor]
            target = day_index[event.date]
            old = visible[target]
            visible[target] = event.close
            if target < i:
                reconcile(target, old, event.close)
            event_cursor += 1

        # 2. Roll each candidate's window forward (the window excludes today).
        for c, window in enumerate(windows):
            leaving = i - window - 1
            if leaving >= 0:
                old = visible[leaving]
                if old is None:
                    missing_in_window[c] -= 1
                else:
                    rolling_sum[c] -= old
            if i > 0:
                entering = visible[i - 1]
                if entering is None:
                    missing_in_window[c] += 1
                else:
                    rolling_sum[c] += entering

            today_quote = visible[i]
            have_full_window = i >= window and missing_in_window[c] == 0
            if today_quote is None or not have_full_window:
                # No fresh signal: carry the previous position forward.
                if i > 0:
                    positions[c][i] = positions[c][i - 1]
            else:
                positions[c][i] = today_quote > rolling_sum[c] / window

        # 3. Segment bookkeeping: select N on the first day, score daily.
        seg_idx = segment_of_day.get(i)
        if seg_idx is None:
            continue

        if current is None or current.index != seg_idx:
            close_segment(current)
            current = SegmentResult(
                index=seg_idx,
                start_date=day,
                end_date=day,
                day_count=0,
                eligible_count=0,
                skipped=False,
                selected_window=None,
            )
        current.end_date = day
        current.day_count += 1

        if current.selected_window is None and not current.skipped:
            # First day of the segment: score the M immediately preceding
            # trading days with prices visible at this 16:30 cut-off.
            start = max(0, i - m_days)
            for j in range(start, i):
                price_today = visible[j]
                price_next = visible[j + 1]
                if price_today is None or price_next is None:
                    continue
                rose = price_next > price_today
                for c in range(width):
                    training_samples[c][seg_idx] += 1
                    if positions[c][j] == rose:
                        training_hits[c][seg_idx] += 1

            current.training = [
                CandidateScore(
                    window=windows[c],
                    hits=training_hits[c][seg_idx],
                    samples=training_samples[c][seg_idx],
                )
                for c in range(width)
            ]
            if all(score.samples == 0 for score in current.training):
                current.skipped = True
            else:
                # Candidates are ascending: the first maximum on
                # (has_samples, hits) keeps the smallest N on a hit tie,
                # and candidates with zero resolved samples never win.
                best = max(
                    current.training,
                    key=lambda score: (score.samples > 0, score.hits),
                )
                current.selected_window = best.window
                current.training_hits = best.hits
                current.training_samples = best.samples

        if not current.skipped:
            chosen = windows.index(current.selected_window)
            final_today = final_close[i]
            final_next = final_close[i + 1]
            if final_today is None or final_next is None:
                current.skipped_predictions += 1
            else:
                current.validation_samples += 1
                if positions[chosen][i] == (final_next > final_today):
                    current.validation_hits += 1

    close_segment(current)
    return result
