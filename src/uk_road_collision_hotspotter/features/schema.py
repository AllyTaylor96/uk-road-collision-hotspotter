"""Polars data contracts for feature extraction.

The schemas deliberately describe each dataset boundary rather than every
intermediate expression. Additional columns are allowed at most boundaries so
new source fields and exploratory features do not require a schema migration.
"""

from collections.abc import Mapping

import polars as pl

from uk_road_collision_hotspotter.features.config import FeatureConfig

COLLISION_INPUT_SCHEMA = pl.Schema(
    {
        "collision_index": pl.String,
        "collision_year": pl.Int64,
        "longitude": pl.Float64,
        "latitude": pl.Float64,
        "collision_severity": pl.Int64,
        "number_of_vehicles": pl.Int64,
        "number_of_casualties": pl.Int64,
        "date": pl.String,
        "day_of_week": pl.Int64,
        "time": pl.String,
        "road_type": pl.Int64,
        "speed_limit": pl.Int64,
        "junction_detail": pl.Int64,
        "light_conditions": pl.Int64,
        "weather_conditions": pl.Int64,
        "road_surface_conditions": pl.Int64,
    }
)

AADF_INPUT_SCHEMA = pl.Schema(
    {
        "road_link_id": pl.String,
        "longitude": pl.Float64,
        "latitude": pl.Float64,
        "annual_average_daily_flow": pl.Float64,
    }
)

EVENT_FEATURE_SCHEMA = pl.Schema(
    {
        "collision_index": pl.String,
        "event_timestamp": pl.Datetime(time_unit="us"),
        "h3_index": pl.String,
        "h3_resolution": pl.Int64,
        "is_ksi": pl.Int8,
        "road_type": pl.Int64,
        "speed_limit": pl.Int64,
        "junction_detail": pl.Int64,
        "light_conditions": pl.Int64,
        "weather_conditions": pl.Int64,
        "road_surface_conditions": pl.Int64,
        "hour_sin": pl.Float64,
        "hour_cos": pl.Float64,
        "day_of_week_sin": pl.Float64,
        "day_of_week_cos": pl.Float64,
        "month_sin": pl.Float64,
        "month_cos": pl.Float64,
        "is_bank_holiday": pl.Boolean,
    }
)

HOTSPOT_FEATURE_SCHEMA = pl.Schema(
    {
        "h3_index": pl.String,
        "h3_resolution": pl.Int64,
        "period_start": pl.Datetime(time_unit="us"),
        "period_end": pl.Datetime(time_unit="us"),
        "annual_average_daily_flow": pl.Float64,
        "exposure": pl.Float64,
    }
)

HOTSPOT_TARGET_SCHEMA = pl.Schema(
    {
        "target_collision_count": pl.UInt32,
        "target_ksi_count": pl.UInt32,
        "target_collision_rate": pl.Float64,
        "target_ksi_rate": pl.Float64,
    }
)


class SchemaValidationError(ValueError):
    """Raised when a Polars DataFrame violates a feature data contract."""


def _history_schema(config: FeatureConfig) -> pl.Schema:
    """Construct a Polars schema for historical collision features based on the config."""
    schema: dict[str, pl.DataType] = {}
    for window in config.history_windows:
        schema.update(
            {
                f"collision_count_{window}": pl.UInt32,
                f"ksi_count_{window}": pl.UInt32,
                f"ksi_ratio_{window}": pl.Float64,
                f"collision_rate_per_day_{window}": pl.Float64,
            }
        )
    return pl.Schema(schema)


def event_feature_schema(config: FeatureConfig) -> pl.Schema:
    """Return the event-feature schema for the configured history windows."""
    return pl.Schema(EVENT_FEATURE_SCHEMA | _history_schema(config))


def hotspot_feature_schema(config: FeatureConfig, *, include_targets: bool) -> pl.Schema:
    """Return the hotspot-feature schema for the configured history windows."""
    schema = HOTSPOT_FEATURE_SCHEMA | _history_schema(config)
    if include_targets:
        schema |= HOTSPOT_TARGET_SCHEMA
    return pl.Schema(schema)


def validate_schema(
    df: pl.DataFrame,
    schema: Mapping[str, pl.DataType],
    *,
    dataset_name: str,
    allow_extra_columns: bool = True,
    required_non_null: tuple[str, ...] = (),
    unique_columns: tuple[str, ...] = (),
) -> pl.DataFrame:
    """Validate column presence, dtypes, nullability, and primary-key uniqueness."""
    missing_columns = schema.keys() - df.schema.keys()
    if missing_columns:
        raise SchemaValidationError(
            f"{dataset_name} is missing required columns: {sorted(missing_columns)}"
        )

    if not allow_extra_columns:
        extra_columns = df.schema.keys() - schema.keys()
        if extra_columns:
            raise SchemaValidationError(
                f"{dataset_name} contains unexpected columns: {sorted(extra_columns)}"
            )

    dtype_mismatches = {
        column: {"expected": expected, "actual": df.schema[column]}
        for column, expected in schema.items()
        if df.schema[column] != expected
    }
    if dtype_mismatches:
        raise SchemaValidationError(
            f"{dataset_name} has incompatible column dtypes: {dtype_mismatches}"
        )

    unknown_required_non_null = set(required_non_null) - schema.keys()
    if unknown_required_non_null:
        raise SchemaValidationError(
            f"Non-null columns are not present in the schema: {sorted(unknown_required_non_null)}"
        )

    null_counts = (
        df.select([pl.col(column).null_count().alias(column) for column in required_non_null]).row(
            0, named=True
        )
        if required_non_null
        else {}
    )
    columns_with_nulls = {column: count for column, count in null_counts.items() if count > 0}
    if columns_with_nulls:
        raise SchemaValidationError(
            f"{dataset_name} has null values in required columns: {columns_with_nulls}"
        )

    unknown_unique_columns = set(unique_columns) - schema.keys()
    if unknown_unique_columns:
        raise SchemaValidationError(
            f"Unique columns are not present in the schema: {sorted(unknown_unique_columns)}"
        )

    for column in unique_columns:
        duplicate_count = len(df) - df.select(column).n_unique()
        if duplicate_count:
            raise SchemaValidationError(
                f"{dataset_name} contains duplicate values in {column!r}: "
                f"{duplicate_count} duplicate row(s)"
            )

    return df


def validate_collision_input(df: pl.DataFrame) -> pl.DataFrame:
    """Validate validated-but-not-yet-featured collision rows."""
    return validate_schema(
        df,
        COLLISION_INPUT_SCHEMA,
        dataset_name="collision input",
        required_non_null=(
            "collision_index",
            "collision_year",
            "longitude",
            "latitude",
            "collision_severity",
            "number_of_vehicles",
            "number_of_casualties",
            "date",
            "day_of_week",
        ),
        unique_columns=("collision_index",),
    )


def validate_aadf_input(df: pl.DataFrame) -> pl.DataFrame:
    """Validate road-link exposure rows before spatial matching."""
    validate_schema(
        df,
        AADF_INPUT_SCHEMA,
        dataset_name="AADF input",
        required_non_null=tuple(AADF_INPUT_SCHEMA.keys()),
        unique_columns=("road_link_id",),
    )
    if df.select((pl.col("annual_average_daily_flow") < 0).any()).item():
        raise SchemaValidationError("AADF input cannot contain negative traffic volumes")
    return df


def validate_event_features(df: pl.DataFrame, config: FeatureConfig) -> pl.DataFrame:
    """Validate collision-level model features."""
    schema = event_feature_schema(config)
    required_non_null = (
        "collision_index",
        "event_timestamp",
        "h3_index",
        "h3_resolution",
        "is_ksi",
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "month_sin",
        "month_cos",
        "is_bank_holiday",
        *(
            column
            for column in schema
            if column.startswith(("collision_count_", "ksi_count_"))
            or column.startswith("collision_rate_per_day_")
        ),
    )
    validate_schema(
        df,
        schema,
        dataset_name="event features",
        required_non_null=required_non_null,
        unique_columns=("collision_index",),
    )
    if df.select(pl.col("is_ksi").is_in([0, 1]).all()).item() is not True:
        raise SchemaValidationError("Event features contain non-binary is_ksi values")
    return df


def validate_hotspot_features(
    df: pl.DataFrame,
    config: FeatureConfig,
    *,
    include_targets: bool,
) -> pl.DataFrame:
    """Validate H3-period rows and their composite primary key."""
    schema = hotspot_feature_schema(config, include_targets=include_targets)
    nullable_columns = {column for column in schema if column.startswith("ksi_ratio_")}
    validate_schema(
        df,
        schema,
        dataset_name="hotspot features",
        required_non_null=tuple(column for column in schema if column not in nullable_columns),
    )
    duplicate_keys = len(df) - df.select("h3_index", "period_start").n_unique()
    if duplicate_keys:
        raise SchemaValidationError(
            "Hotspot features contain duplicate (h3_index, period_start) keys: "
            f"{duplicate_keys} duplicate row(s)"
        )
    return df
