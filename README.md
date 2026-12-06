# UK Road Junction Risk & Collision Severity Predictor

An end-to-end geospatial machine learning pipeline that ingests UK Department for Transport (DfT) collision data, aggregates road networks into spatial grids, and predicts high-risk collision hotspots and severe injury probabilities at specific junctions.

This `README.md` is a plan for the project. While it is mainly to be used as an up-to-date reflection of my coding and problem solving abilities, it would be nice if it was actually useful!

---

## 1. What are we doing and why?
* **Objectives:**
   * predict (1) relative collision risk density per spatial cell/junction over a forward time window.
   * calculate (2) conditional probability of a **Killed or Seriously Injured (KSI)** outcome given collision conditions.
* **Target users:** Local councils, highway planners and emergency service dispatchers looking to prioritise areas for junction redesign or speed camera placement.
* **Core ML Difficulties:** Extreme spatial-temporal sparsity, severe class imbalance (~15–20% KSI vs. Slight), and strict prevention of future-to-past data leakage.

---

## 2. Data Sources & Automated Ingestion
All data will be sourced programmatically from `data.gov.uk` / DfT open endpoints.

### Primary Datasets
1. **DfT Road Safety Data (STATS19):**
   * *Collisions table:* Coordinates (`latitude`, `longitude`), timestamp, road type, speed limit, junction detail, light/weather/road surface conditions.
   * *Vehicles & Casualties tables:* Vehicle types (HGV, motorcycle, pedal cycle), driver age bands, casualty severity (`Fatal`, `Serious`, `Slight`).
2. **DfT Road Traffic Counts (AADF - Annual Average Daily Flow):**
   * *Purpose:* Normalise raw accident counts against traffic volume (exposure denominator) so busy motorways aren't falsely flagged over dangerous rural junctions.

### Ingestion Architecture (`src/ingestion/`)
* **Fetcher (`fetch.py`):** Use `httpx` with retry logic and ETag/Last-Modified header checks to download annual/provisional CSVs from `data.dft.gov.uk` only when upstream files change.
* **Schema & Quality Gate (`validate.py`):** Use `Pandera` to enforce data contracts (e.g., valid UK bounding box coordinates, expected categorical codes for `junction_detail`, non-null timestamps) before writing to storage.
* **Storage Format:** Convert raw CSVs via `Polars`/`Pandas` into **Hive-partitioned Parquet files** (`data/raw/year=YYYY/part.parquet`) for fast, zero-copy analytical queries.

---

## 3. Feature Engineering & Spatial Indexing (`src/features/`)
* **Spatial Aggregation:** Map raw `(lat, lon)` points from crash data, to **Uber H3 Hexagonal Grids** (Resolution 9 or 10, ~100m–250m diameter) to group junction clusters cleanly.
* **Exposure Normalisation:** Spatial join (nearest road link via `GeoPandas` / `BallTree`) to attach AADF traffic volume metrics to each H3 cell.
* **Lag & Rolling Window Features (Leakage-Safe):**
  * Historical collision counts and KSI ratios per H3 cell over rolling 6-month, 12-month, and 36-month windows prior to prediction timestamp T.
  * Cyclical time encodings (`sin`/`cos` for hour of day, day of week, month) + UK bank holiday flags.
  * Interaction features: `speed_limit × road_surface_condition`, `junction_type × light_conditions`.

---

## 4. Modelling & Validation Strategy (`src/models/`)

### Validation Split (No Random Splits)
* **Temporal Rolling-Origin Split:**
  * *Train:* Years \(Y_{t-4}\) to \(Y_{t-2}\)
  * *Validation (Tuning):* Year \(Y_{t-1}\)
  * *Holdout Test:* Year \(Y_t\) (most recent full year)

### Model Progression
1. **Baseline:** Logistic Regression (for KSI classification) and Historical Moving Average (for hotspot ranking) to establish minimum viable benchmarks.
2. **Gradient Boosted Trees:** `LightGBM` / `CatBoost` tuned via `Optuna`.
   * *Imbalance Handling:* Class-weighted focal/log-loss + post-hoc **Isotonic / Platt Probability Calibration** (critical for reliable risk scoring).
3. **Explainability:** `SHAP` summary and local force plots to explain *why* a specific junction scores high risk (e.g., unlit roundabout + 60mph limit + wet surface).

### Evaluation Metrics
* **Probability Calibration:** Brier Score & Log-Loss (primary metrics for calibrated risk probabilities).
* **Discrimination:** PR-AUC (Precision-Recall AUC, preferred over ROC-AUC due to KSI class imbalance).
* **Hotspot Ranking:** Precision@K / NDCG@K (evaluating how accurately the top K flagged junctions capture actual future collisions).

---

## 5. Planned Repository Structure & MLOps Standards

```text
uk-road-collision-hotspotter/
├── .github/workflows/ci.yml   # Run ruff linting + pytest on push
├── configs/                   # YAML configs for H3 resolution, feature windows, hyperparams
├── data/                      # Git-ignored; partitioned Parquet outputs (raw/ -> processed/)
├── notebooks/                 # Lightweight EDA & SHAP visualization only
├── src/
│   ├── ingestion/             # Automated DfT downloader, Pandera schemas, Parquet writer
│   ├── features/              # H3 indexing, spatial joins, leakage-tested lag features
│   ├── models/                # Training, Optuna tuning, probability calibration, evaluation
│   └── api/                   # FastAPI serving endpoint (/predict-risk, /hotspot-rank)
├── tests/                     # Unit tests (specifically testing temporal leakage prevention)
├── Dockerfile                 # Multi-stage build for lightweight inference container
├── pyproject.toml             # Dependency management via uv
└── README.md                  # This spec sheet + benchmark results
```

