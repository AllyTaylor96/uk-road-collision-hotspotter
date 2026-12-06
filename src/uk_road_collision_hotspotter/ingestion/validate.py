import pandera.polars as pa
import polars as pl


class CollisionSchema(pa.DataFrameModel):
    """Pandera data validation contract for DfT STATS19 collision tables."""

    collision_index: str = pa.Field(unique=True, nullable=False)
    collision_year: int = pa.Field(ge=1979, le=2030)
    longitude: float = pa.Field(ge=-9.0, le=2.5, nullable=True)  # Great Britain bounding box
    latitude: float = pa.Field(ge=49.5, le=61.5, nullable=True)
    collision_severity: int = pa.Field(isin=[1, 2, 3])  # 1: Fatal, 2: Serious, 3: Slight
    number_of_vehicles: int = pa.Field(ge=1)
    number_of_casualties: int = pa.Field(ge=1)
    date: str = pa.Field(nullable=False)
    day_of_week: int = pa.Field(isin=[1, 2, 3, 4, 5, 6, 7])
    time: str = pa.Field(nullable=True)
    road_type: int = pa.Field(nullable=True)
    speed_limit: int = pa.Field(nullable=True)
    junction_detail: int = pa.Field(nullable=True)
    light_conditions: int = pa.Field(nullable=True)
    weather_conditions: int = pa.Field(nullable=True)
    road_surface_conditions: int = pa.Field(nullable=True)

    class Config:
        strict = False  # Allow extra DfT metadata columns without failing validation
        coerce = True   # Coerce string/numeric types cleanly during CSV parsing


def validate_collisions(df: pl.DataFrame) -> pl.DataFrame:
    """Normalizes column names and validates a STATS19 collisions Polars DataFrame."""
    # DfT occasionally uses 'accident_index' in older files vs 'collision_index' in newer ones
    rename_map = {
        "accident_index": "collision_index",
        "accident_year": "collision_year",
        "accident_severity": "collision_severity",
    }
    existing_renames = {k: v for k, v in rename_map.items() if k in df.columns}
    if existing_renames:
        df = df.rename(existing_renames)

    # Filter out rows missing coordinates before bounding-box validation
    df = df.filter(pl.col("latitude").is_not_null() & pl.col("longitude").is_not_null())

    return CollisionSchema.validate(df)

