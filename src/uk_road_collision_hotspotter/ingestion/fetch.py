import logging
from pathlib import Path

import httpx
import polars as pl
import typer

from uk_road_collision_hotspotter.ingestion.validate import validate_collisions

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://data.dft.gov.uk/road-accidents-safety-data"
app = typer.Typer(help="Automated DfT STATS19 ingestion pipeline.")


def build_dft_url(table: str, year: int) -> str:
    """Constructs the official DfT STATS19 CSV URL."""
    return f"{BASE_URL}/dft-road-casualty-statistics-{table}-{year}.csv"


def download_csv(url: str, dest_path: Path, force: bool = False) -> Path:
    """Streams a CSV file from DfT to disk if not already cached."""
    if dest_path.exists() and not force:
        logger.info(f"Cache hit: {dest_path} already exists. Skipping download.")
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading {url} -> {dest_path}")

    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in response.iter_bytes(chunk_size=8192):
                    f.write(chunk)

    logger.info(f"Saved {dest_path} ({dest_path.stat().st_size / 1e6:.2f} MB)")
    return dest_path


def ingest_year(year: int, data_dir: Path = Path("data"), force: bool = False) -> Path:
    """Downloads, validates, and converts a single year of collision data to Parquet."""
    csv_path = data_dir / "staging" / f"collisions_{year}.csv"
    parquet_path = data_dir / "raw" / "collisions" / f"year={year}" / "part.parquet"

    url = build_dft_url(table="collision", year=year)
    download_csv(url=url, dest_path=csv_path, force=force)

    logger.info(f"Reading and validating {csv_path} with Polars + Pandera...")
    # infer_schema_length=10000 prevents mixed-type inference errors on large DfT CSVs
    raw_df = pl.read_csv(csv_path, null_values=["-1", "NULL", "NA", ""], infer_schema_length=10000)

    validated_df = validate_collisions(raw_df)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    validated_df.write_parquet(parquet_path, compression="zstd")
    logger.info(f"Wrote {len(validated_df):,} validated rows to {parquet_path}")

    return parquet_path


@app.command()
def run(
    years: list[int] = typer.Option(
        [2022, 2023, 2024, 2025], help="Years of STATS19 data to ingest"
    ),
    data_dir: Path = typer.Option(Path("data"), help="Base directory for data artifacts"),
    force: bool = typer.Option(False, help="Force re-download even if cached CSV exists"),
) -> None:
    """Ingest multiple years of DfT STATS19 collision data."""
    for year in years:
        try:
            ingest_year(year=year, data_dir=data_dir, force=force)
        except httpx.HTTPStatusError as e:
            logger.error(f"Failed to fetch year {year} (HTTP {e.response.status_code}): {e}")


if __name__ == "__main__":
    app()
