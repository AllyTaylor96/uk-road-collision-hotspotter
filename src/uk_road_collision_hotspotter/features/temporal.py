"""Timestamp normalization and leakage-safe calendar feature generation."""

from math import pi
from typing import Literal

import holidays
import polars as pl

MissingTimePolicy = Literal["error", "midnight"]


class TemporalFeatureError(ValueError):
    """Raised when source timestamps cannot be normalized safely."""


def normalize_event_timestamps(
    df: pl.DataFrame,
    *,
    missing_time_policy: MissingTimePolicy = "error",
) -> pl.DataFrame:
    """Parse STATS19 date/time strings into a naive event timestamp."""
    if missing_time_policy not in ("error", "midnight"):
        raise TemporalFeatureError(
            f"Unknown missing_time_policy {missing_time_policy!r}; expected 'error' or 'midnight'"
        )

    missing_columns = {"date", "time"} - set(df.columns)
    if missing_columns:
        raise TemporalFeatureError(
            f"Cannot normalize timestamps; missing source columns: {sorted(missing_columns)}"
        )

    missing_dates = df["date"].null_count()
    if missing_dates:
        raise TemporalFeatureError(
            f"Cannot normalize timestamps; {missing_dates} row(s) have a missing date"
        )

    missing_times = df["time"].null_count()
    if missing_times and missing_time_policy == "error":
        raise TemporalFeatureError(
            f"Cannot normalize timestamps; {missing_times} row(s) have a missing time. "
            "Pass missing_time_policy='midnight' to explicitly approximate them."
        )

    result = df.with_columns(
        pl.concat_str(
            [pl.col("date"), pl.col("time").fill_null("00:00")],
            separator=" ",
        )
        .str.to_datetime(format="%d/%m/%Y %H:%M", strict=False)
        .alias("event_timestamp")
    )

    invalid_timestamps = result["event_timestamp"].null_count()
    if invalid_timestamps:
        raise TemporalFeatureError(
            f"Cannot normalize timestamps; {invalid_timestamps} row(s) have an invalid "
            "date/time value"
        )
    return result


def _cyclical_expressions(
    timestamp: pl.Expr,
) -> list[pl.Expr]:
    hour = timestamp.dt.hour()
    day_of_week = timestamp.dt.weekday() - 1
    month = timestamp.dt.month() - 1

    return [
        ((hour * (2 * pi / 24)).sin()).alias("hour_sin"),
        ((hour * (2 * pi / 24)).cos()).alias("hour_cos"),
        ((day_of_week * (2 * pi / 7)).sin()).alias("day_of_week_sin"),
        ((day_of_week * (2 * pi / 7)).cos()).alias("day_of_week_cos"),
        ((month * (2 * pi / 12)).sin()).alias("month_sin"),
        ((month * (2 * pi / 12)).cos()).alias("month_cos"),
    ]


def add_temporal_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add calendar, bank-holiday, and cyclical time features."""
    if "event_timestamp" not in df.columns:
        raise TemporalFeatureError(
            "Temporal features require an 'event_timestamp' column. "
            "Call normalize_event_timestamps first."
        )
    if df["event_timestamp"].dtype != pl.Datetime("us"):
        raise TemporalFeatureError("event_timestamp must have dtype Datetime(time_unit='us')")
    if df["event_timestamp"].null_count():
        raise TemporalFeatureError("event_timestamp cannot contain null values")

    years = df["event_timestamp"].dt.year().unique().to_list()
    uk_holidays = holidays.country_holidays("GB", years=years)
    holiday_dates = list(uk_holidays)
    timestamp = pl.col("event_timestamp")

    return df.with_columns(
        timestamp.dt.date().is_in(holiday_dates).alias("is_bank_holiday"),
        *_cyclical_expressions(timestamp),
    )


def build_temporal_features(
    df: pl.DataFrame,
    *,
    missing_time_policy: MissingTimePolicy = "error",
) -> pl.DataFrame:
    """Normalize timestamps and append the complete temporal feature set."""
    return add_temporal_features(
        normalize_event_timestamps(df, missing_time_policy=missing_time_policy)
    )
