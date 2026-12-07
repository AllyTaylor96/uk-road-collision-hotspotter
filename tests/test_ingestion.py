from pathlib import Path
from unittest.mock import MagicMock, patch

import pandera.errors
import polars as pl
import pytest

from uk_road_collision_hotspotter.ingestion.fetch import build_dft_url, ingest_year
from uk_road_collision_hotspotter.ingestion.validate import validate_collisions


@pytest.fixture
def valid_collision_df() -> pl.DataFrame:
    """Provides a minimal valid STATS19 collision DataFrame for testing."""
    return pl.DataFrame(
        [
            pl.Series("collision_index", ["20240100001", "20240100002"]),
            pl.Series("collision_year", [ 2024, 2024 ]),
            pl.Series("longitude", [-4.4236, -0.1276]),  # Paisley & London
            pl.Series("latitude", [55.8456, 51.5072]),
            pl.Series("collision_severity", [ 2, 3 ]),     # 2 = Serious, 3 = Slight
            pl.Series("number_of_vehicles", [ 2, 1 ]),
            pl.Series("number_of_casualties", [ 1, 1 ]),
            pl.Series("date", ["15/03/2024", "16/03/2024"]),
            pl.Series("day_of_week", [ 6, 7 ]),            # 1 = Sunday .. 7 = Saturday
            pl.Series("time", ["14:30", "08:15"]),
            pl.Series("road_type", [ 3, 6 ]),              # 3 = Dual carriageway, 6 = Single carriageway
            pl.Series("speed_limit", [ 60, 30 ]),
            pl.Series("junction_detail", [ 3, 0 ]),        # 3 = T junction, 0 = Not at junction
            pl.Series("light_conditions", [ 1, 1 ]),       # 1 = Daylight
            pl.Series("weather_conditions", [ 1, 2 ]),     # 1 = Fine, 2 = Raining
            pl.Series("road_surface_conditions", [ 1, 2 ]),  # 1 = Dry, 2 = Wet or damp
        ]
    )


# --- Schema & Validation Tests ---


def test_validate_collisions_happy_path(valid_collision_df: pl.DataFrame) -> None:
    """Valid rows pass Pandera validation untouched."""
    result = validate_collisions(valid_collision_df)
    assert len(result) == 2
    assert result["collision_index"].to_list() == ["20240100001", "20240100002"]


def test_validate_collisions_renames_legacy_columns(valid_collision_df: pl.DataFrame) -> None:
    """Older DfT files using 'accident_*' column names are normalized automatically."""
    legacy_df = valid_collision_df.rename(
        {
            "collision_index": "accident_index",
            "collision_year": "accident_year",
            "collision_severity": "accident_severity",
        }
    )
    result = validate_collisions(legacy_df)
    assert "collision_index" in result.columns
    assert "collision_year" in result.columns
    assert "collision_severity" in result.columns


def test_validate_collisions_drops_null_coordinates(valid_collision_df: pl.DataFrame) -> None:
    """Rows with missing lat/lon are cleanly filtered out before schema checks."""
    df_with_nulls = valid_collision_df.with_columns(
        pl.Series("latitude", [55.8456, None]),
    )
    result = validate_collisions(df_with_nulls)
    assert len(result) == 1
    assert result["collision_index"].to_list() == ["20240100001"]


@pytest.mark.parametrize(
    ("bad_column", "bad_values"),
    [
        ("latitude", [10.0, 51.5072]),          # Outside UK bounding box
        ("longitude", [45.0, -0.1276]),         # Outside UK bounding box
        ("collision_severity", [99, 3]),        # Invalid STATS19 severity code (must be 1, 2, 3)
        ("day_of_week", [8, 7]),                # Invalid day code (must be 1..7)
        ("number_of_vehicles", [0, 1]),         # Must be >= 1
        ("collision_index", ["DUP1", "DUP1"]),  # Primary key must be unique
    ],
)
def test_validate_collisions_rejects_invalid_data(
    valid_collision_df: pl.DataFrame,
    bad_column: str,
    bad_values: list,
) -> None:
    """Pandera raises SchemaError when data violates domain constraints."""
    corrupted_df = valid_collision_df.with_columns(pl.Series(bad_column, bad_values))
    with pytest.raises(pandera.errors.SchemaError):
        validate_collisions(corrupted_df)


# --- Fetch & Parquet Pipeline Tests ---

def test_build_dft_url() -> None:
    """URL builder formats official DfT STATS19 endpoints properly."""
    url = build_dft_url(table="collision", year=2024)
    expected = (
            "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2024.csv"
    )
    assert url == expected


def test_ingest_year_writes_partitioned_parquet(
    tmp_path: Path,
    valid_collision_df: pl.DataFrame,
) -> None:
    """End-to-end ingestion test using a mocked download and temporary directory."""
    # Pre-populate staging CSV to simulate a completed download
    staging_csv = tmp_path / "staging" / "collisions_2024.csv"
    staging_csv.parent.mkdir(parents=True, exist_ok=True)
    valid_collision_df.write_csv(staging_csv)

    with patch("uk_road_collision_hotspotter.ingestion.fetch.download_csv") as mock_download:
        mock_download.return_value = staging_csv
        output_parquet = ingest_year(year=2024, data_dir=tmp_path, force=False)

    assert output_parquet == tmp_path / "raw" / "collisions" / "year=2024" / "part.parquet"
    assert output_parquet.exists()

    written_df = pl.read_parquet(output_parquet)
    assert len(written_df) == 2
    assert written_df.schema["collision_severity"] == pl.Int64


def test_download_csv_skips_when_cached(tmp_path: Path) -> None:
    """Verify download_csv respects existing files unless force=True."""
    from uk_road_collision_hotspotter.ingestion.fetch import download_csv

    cached_file = tmp_path / "cached.csv"
    cached_file.write_text("dummy,data\n1,2\n")

    with patch("httpx.Client") as mock_client:
        result = download_csv("https://example.com", cached_file, force=False)
        assert result == cached_file
        mock_client.assert_not_called()

