"""Hand-verifiable ~20-row toy proofs for Pillar 2 (`Cainiao-AI/LaDe`) Module 0.

Demonstrates three real-world last-mile data hazards observed in live `LaDe` peeks:
  1. Naive raw elapsed dwell (`finish - accept`) massively overstates overnight and
     weekend-spanning orders compared to exact business-hour dwell (`08:00-20:00`, Mon-Fri).
  2. Clock-skew / inverted timestamps (`finish < accept`) silently bias naive mean dwell
     unless quarantined, whereas minor GPS ping lag (`accept_gps_time < accept_time`) is
     a benign telemetry offset that should be flagged rather than dropped.
  3. Early pickups (`pickup_time < time_window_start`) are NOT late SLA breaches; a naive
     out-of-window check (`not (start <= pickup <= end)`) inflates the SLA breach rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import polars as pl


@dataclass(frozen=True, slots=True)
class ToyDwellComparison:
    total_rows: int
    quarantined_inverted_rows: int
    gps_skew_flagged_rows: int
    early_pickup_rows: int
    naive_mean_elapsed_min: float
    clean_raw_elapsed_min: float
    clean_business_hour_dwell_min: float
    overnight_inflation_ratio: float
    naive_out_of_window_breach_rate: float
    true_late_sla_breach_rate: float


def compute_business_hour_minutes(
    start: datetime,
    end: datetime,
    *,
    open_time: time = time(8, 0),
    close_time: time = time(20, 0),
    holidays: frozenset[date] = frozenset(),
) -> float:
    """Exact business-hour minutes between `start` and `end` (Mon-Fri, excluding holidays)."""
    if end <= start:
        return 0.0

    total_seconds = 0.0
    cursor = start.date()
    end_date = end.date()

    while cursor <= end_date:
        if cursor.weekday() < 5 and cursor not in holidays:
            win_start = datetime.combine(cursor, open_time)
            win_end = datetime.combine(cursor, close_time)
            overlap_start = max(start, win_start)
            overlap_end = min(end, win_end)
            if overlap_end > overlap_start:
                total_seconds += (overlap_end - overlap_start).total_seconds()
        cursor += timedelta(days=1)

    return total_seconds / 60.0


def build_toy_lade_dataset() -> pl.DataFrame:
    """Return a 20-row hand-verifiable LaDe-style dataset covering 5 real operational regimes.

    Regimes:
      - Rows 1-10: Standard daytime deliveries/pickups (60 min exact dwell, on-time).
      - Rows 11-14: Overnight carry-over (19:30 -> next day 08:30: naive 780m, biz 60m).
      - Rows 15-16: Weekend-spanning (Fri 19:00 -> Mon 09:00: naive 3,720m, biz 120m).
      - Rows 17-18: Clock-skew cases:
          * Row 17: Hard timestamp inversion (`finish < accept`, -30m) -> MUST quarantine.
          * Row 18: Benign GPS ping skew (`accept_gps_time` 2m before `accept_time`, 60m dwell).
      - Rows 19-20: Early pickups (`pickup_time < time_window_start`, 30m dwell, NOT late).
    """
    rows: list[dict[str, object]] = []

    # Rows 1-10: 10 standard daytime tasks (Mon 2022-09-05, exact 60 min each, on-time)
    for i in range(1, 11):
        acc = datetime(2022, 9, 5, 9, 0) + timedelta(minutes=10 * (i - 1))
        fin = acc + timedelta(minutes=60)
        rows.append(
            {
                "order_id": i,
                "regime": "daytime_normal",
                "accept_time": acc,
                "accept_gps_time": acc,
                "finish_time": fin,
                "time_window_start": acc,
                "time_window_end": acc + timedelta(minutes=120),
            }
        )

    # Rows 11-14: 4 overnight carry-over tasks (Mon 19:30 -> Tue 08:30)
    # Naive elapsed = 780 min; Business-hour dwell = 30 + 30 = 60 min (13x inflation!)
    for i in range(11, 15):
        acc = datetime(2022, 9, 5, 19, 30)
        fin = datetime(2022, 9, 6, 8, 30)
        rows.append(
            {
                "order_id": i,
                "regime": "overnight_carryover",
                "accept_time": acc,
                "accept_gps_time": acc,
                "finish_time": fin,
                "time_window_start": acc,
                "time_window_end": datetime(2022, 9, 6, 10, 0),
            }
        )

    # Rows 15-16: 2 weekend-spanning tasks (Fri 2022-09-09 19:00 -> Mon 2022-09-12 09:00)
    # Naive elapsed = 3,720 min (62h); Business-hour dwell = 60 (Fri) + 60 (Mon) = 120 min (31x!)
    # Both are genuine late SLA breaches (window ended Mon 08:30).
    for i in range(15, 17):
        acc = datetime(2022, 9, 9, 19, 0)
        fin = datetime(2022, 9, 12, 9, 0)
        rows.append(
            {
                "order_id": i,
                "regime": "weekend_span_late",
                "accept_time": acc,
                "accept_gps_time": acc,
                "finish_time": fin,
                "time_window_start": acc,
                "time_window_end": datetime(2022, 9, 12, 8, 30),
            }
        )

    # Row 17: Hard timestamp inversion (finish 30 min BEFORE accept) -> quarantine
    rows.append(
        {
            "order_id": 17,
            "regime": "inverted_timestamp",
            "accept_time": datetime(2022, 9, 6, 11, 0),
            "accept_gps_time": datetime(2022, 9, 6, 11, 0),
            "finish_time": datetime(2022, 9, 6, 10, 30),
            "time_window_start": datetime(2022, 9, 6, 11, 0),
            "time_window_end": datetime(2022, 9, 6, 13, 0),
        }
    )

    # Row 18: Minor GPS ping skew (accept_gps_time is 2 min before accept_time), valid 60m dwell
    rows.append(
        {
            "order_id": 18,
            "regime": "benign_gps_skew",
            "accept_time": datetime(2022, 9, 6, 13, 12),
            "accept_gps_time": datetime(2022, 9, 6, 13, 10),
            "finish_time": datetime(2022, 9, 6, 14, 12),
            "time_window_start": datetime(2022, 9, 6, 13, 0),
            "time_window_end": datetime(2022, 9, 6, 15, 0),
        }
    )

    # Rows 19-20: Early pickups (accepted 16:00, finished 16:30, promised window 17:00-19:00)
    # Naive "outside [start, end]" check falsely flags these as SLA breaches!
    for i in range(19, 21):
        acc = datetime(2022, 9, 6, 16, 0)
        fin = datetime(2022, 9, 6, 16, 30)
        rows.append(
            {
                "order_id": i,
                "regime": "early_pickup",
                "accept_time": acc,
                "accept_gps_time": acc,
                "finish_time": fin,
                "time_window_start": datetime(2022, 9, 6, 17, 0),
                "time_window_end": datetime(2022, 9, 6, 19, 0),
            }
        )

    return pl.DataFrame(rows)


def evaluate_toy_clock_skew_and_dwell(df: pl.DataFrame | None = None) -> ToyDwellComparison:
    """Compare naive elapsed/SLA calculations vs. quarantined business-hour dwell math."""
    data = df if df is not None else build_toy_lade_dataset()

    raw_elapsed = [
        (fin - acc).total_seconds() / 60.0
        for acc, fin in zip(
            data["accept_time"].to_list(), data["finish_time"].to_list(), strict=True
        )
    ]
    naive_mean = sum(raw_elapsed) / len(raw_elapsed)

    # Separate inverted timestamps (quarantine) from valid tasks
    valid_mask = [e >= 0.0 for e in raw_elapsed]
    quarantined_inverted = sum(1 for v in valid_mask if not v)

    gps_skew_flagged = sum(
        1
        for acc, gps in zip(
            data["accept_time"].to_list(), data["accept_gps_time"].to_list(), strict=True
        )
        if gps < acc
    )

    valid_df = data.filter(pl.Series(valid_mask))
    clean_raw = [
        (fin - acc).total_seconds() / 60.0
        for acc, fin in zip(
            valid_df["accept_time"].to_list(), valid_df["finish_time"].to_list(), strict=True
        )
    ]
    clean_biz = [
        compute_business_hour_minutes(acc, fin)
        for acc, fin in zip(
            valid_df["accept_time"].to_list(), valid_df["finish_time"].to_list(), strict=True
        )
    ]

    # Overnight inflation ratio on overnight_carryover regime
    overnight = valid_df.filter(pl.col("regime") == "overnight_carryover")
    ov_raw = sum(
        (fin - acc).total_seconds() / 60.0
        for acc, fin in zip(
            overnight["accept_time"].to_list(), overnight["finish_time"].to_list(), strict=True
        )
    )
    ov_biz = sum(
        compute_business_hour_minutes(acc, fin)
        for acc, fin in zip(
            overnight["accept_time"].to_list(), overnight["finish_time"].to_list(), strict=True
        )
    )

    # Early pickup vs. true late SLA breach (evaluated on valid rows)
    early_pickups = 0
    naive_out_of_window = 0
    true_late = 0
    for fin, ws, we in zip(
        valid_df["finish_time"].to_list(),
        valid_df["time_window_start"].to_list(),
        valid_df["time_window_end"].to_list(),
        strict=True,
    ):
        if fin < ws:
            early_pickups += 1
        if not (ws <= fin <= we):
            naive_out_of_window += 1
        if fin > we:
            true_late += 1

    n_valid = valid_df.height
    return ToyDwellComparison(
        total_rows=data.height,
        quarantined_inverted_rows=quarantined_inverted,
        gps_skew_flagged_rows=gps_skew_flagged,
        early_pickup_rows=early_pickups,
        naive_mean_elapsed_min=naive_mean,
        clean_raw_elapsed_min=sum(clean_raw) / n_valid,
        clean_business_hour_dwell_min=sum(clean_biz) / n_valid,
        overnight_inflation_ratio=ov_raw / ov_biz,
        naive_out_of_window_breach_rate=naive_out_of_window / n_valid,
        true_late_sla_breach_rate=true_late / n_valid,
    )
