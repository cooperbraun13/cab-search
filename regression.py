from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
ZONE_GRAPH_PATH = PROCESSED_DATA_DIR / "zone_graph.json"
PREDICTIONS_PATH = PROCESSED_DATA_DIR / "zone_predictions.json"
HISTORICAL_PICKUPS_PATH = PROCESSED_DATA_DIR / "historical_pickups.json"
MODEL_METRICS_PATH = PROCESSED_DATA_DIR / "model_metrics.json"
NYC_BOROUGHS = {"Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"}

TRIP_FILES = [
    RAW_DATA_DIR / "yellow_tripdata_2026-08.parquet",
    RAW_DATA_DIR / "yellow_tripdata_2026-09.parquet",
]

# Federal holiday within the Aug-Sep 2026 dataset (Labor Day: first Monday of Sept)
HOLIDAY_DATES = {pd.Timestamp("2026-09-07").date()}

# Chronological split boundaries (Aug 1-7 provides the 7-day lag for Aug 8-14)
DATA_START = pd.Timestamp("2026-08-01")
TRAIN_START = pd.Timestamp("2026-08-08 00:00:00")
VAL_START = pd.Timestamp("2026-09-17 00:00:00")   # 1 full week validation (Sep 17-23)
TEST_START = pd.Timestamp("2026-09-24 00:00:00")  # 1 full week test (Sep 24-30)
DATA_END = pd.Timestamp("2026-10-01")

DAY_NAME_MAP = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}


def _hour_to_tod(hour_series: pd.Series) -> pd.Series:
    """Bucket hour of day (0-23) into 5 NYC taxi demand periods."""
    return pd.cut(
        hour_series,
        bins=[-1, 5, 9, 15, 19, 23],
        labels=["late_night", "morning_rush", "midday", "evening_rush", "night"],
    ).astype(str)


def _normalize_day(day_of_week: int | str) -> int:
    """Accept day_of_week as int (0=Mon..6=Sun) or string name."""
    if isinstance(day_of_week, int):
        if 0 <= day_of_week <= 6:
            return day_of_week
        raise ValueError(f"day_of_week int must be in 0..6, got {day_of_week}")
    key = str(day_of_week).strip().lower()
    if key in DAY_NAME_MAP:
        return DAY_NAME_MAP[key]
    raise ValueError(f"Unrecognized day_of_week: {day_of_week}")


def load_valid_zones() -> list[int]:
    """Load the taxi zone IDs in the five NYC boroughs."""
    zones = pd.read_csv(RAW_DATA_DIR / "taxi_zone_lookup.csv", usecols=["LocationID", "Borough"])
    return sorted(zones.loc[zones["Borough"].isin(NYC_BOROUGHS), "LocationID"])


def load_and_clean_trips(valid_zones: list[int]) -> pd.DataFrame:
    """Load August and September yellow taxi trip records and remove invalid rows."""
    cols = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "PULocationID",
        "trip_distance",
        "fare_amount",
    ]
    frames = [pd.read_parquet(path, columns=cols) for path in TRIP_FILES]
    trips = pd.concat(frames, ignore_index=True)

    pickup_time = trips["tpep_pickup_datetime"]
    dropoff_time = trips["tpep_dropoff_datetime"]
    in_window = pickup_time.between(DATA_START, DATA_END, inclusive="left")
    # A pre-test record must have its fare and dropoff available before the test week.
    available_at_cutoff = (pickup_time >= TEST_START) | (dropoff_time < TEST_START)
    duration_min = (dropoff_time - pickup_time).dt.total_seconds() / 60.0

    valid_mask = (
        in_window
        & available_at_cutoff
        & (duration_min >= 1.0)
        & (duration_min <= 180.0)
        & (trips["fare_amount"] > 0.0)
        & (trips["fare_amount"] <= 500.0)
        & (trips["trip_distance"] > 0.0)
        & (trips["trip_distance"] <= 100.0)
        & (trips["PULocationID"].isin(valid_zones))
    )

    cleaned = trips.loc[valid_mask, ["tpep_pickup_datetime", "PULocationID", "fare_amount"]].copy()
    cleaned["PULocationID"] = cleaned["PULocationID"].astype(int)
    print(f"Loaded {len(trips):,} raw trips -> {len(cleaned):,} valid trips after cleaning.")
    return cleaned


def build_zone_hour_dataset(trips: pd.DataFrame, valid_zones: list[int]) -> pd.DataFrame:
    """Aggregate trips by (PULocationID, pickup_hour) and engineer model features."""
    trips["pickup_hour"] = trips["tpep_pickup_datetime"].dt.floor("h")

    agg = (
        trips.groupby(["PULocationID", "pickup_hour"], as_index=False)
        .agg(
            pickup_count=("fare_amount", "size"),
            avg_fare=("fare_amount", "mean"),
        )
    )

    # Build complete zone x hour grid so zero-pickup hours are explicitly included
    all_hours = pd.date_range(DATA_START, DATA_END, freq="h", inclusive="left")
    full_index = pd.MultiIndex.from_product(
        [valid_zones, all_hours],
        names=["PULocationID", "pickup_hour"],
    )
    df = (
        agg.set_index(["PULocationID", "pickup_hour"])
        .reindex(full_index)
        .reset_index()
    )
    df["pickup_count"] = df["pickup_count"].fillna(0).astype(int)

    # Sort before computing 1-week (168-hour) lag per zone
    df = df.sort_values(["PULocationID", "pickup_hour"]).reset_index(drop=True)
    df["prev_week_pickups"] = df.groupby("PULocationID")["pickup_count"].shift(168)

    # Temporal & interaction features matching the proposal
    df["day_of_week"] = df["pickup_hour"].dt.day_of_week
    df["hour"] = df["pickup_hour"].dt.hour
    df["hour_of_week"] = df["day_of_week"] * 24 + df["hour"]
    df["time_of_day"] = _hour_to_tod(df["hour"])
    df["zone_x_tod"] = df["PULocationID"].astype(str) + "_" + df["time_of_day"]
    df["is_holiday"] = df["pickup_hour"].dt.date.isin(HOLIDAY_DATES).astype(int)

    return df.reset_index(drop=True)


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split zone-hour data chronologically into train, validation, and test sets."""
    train_df = df[df["pickup_hour"].between(TRAIN_START, VAL_START, inclusive="left")].copy()
    val_df = df[(df["pickup_hour"] >= VAL_START) & (df["pickup_hour"] < TEST_START)].copy()
    test_df = df[df["pickup_hour"] >= TEST_START].copy()
    return train_df, val_df, test_df


def build_pipeline(use_interactions: bool = True, alpha: float | None = None) -> Pipeline:
    """Create a scikit-learn Pipeline with scaling, one-hot encoding, and Linear/Ridge regression."""
    num_features = ["prev_week_pickups", "is_holiday"]
    cat_features = ["PULocationID", "hour_of_week"]
    if use_interactions:
        cat_features.append("zone_x_tod")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    model = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def select_and_train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> tuple[str, Pipeline, list[dict], dict[str, float]]:
    """Compare candidate feature/regularization configs on validation RMSE, then evaluate on test."""
    feature_cols = ["PULocationID", "hour_of_week", "is_holiday", "prev_week_pickups", "zone_x_tod"]

    candidates = [
        ("LinearRegression (base)", False, None),
        ("LinearRegression (+ zone x tod)", True, None),
        ("Ridge (alpha=0.1, + zone x tod)", True, 0.1),
        ("Ridge (alpha=1.0, + zone x tod)", True, 1.0),
        ("Ridge (alpha=10.0, + zone x tod)", True, 10.0),
    ]

    val_results = []
    best_cfg = None
    best_val_rmse = float("inf")

    for name, use_interactions, alpha in candidates:
        pipe = build_pipeline(use_interactions=use_interactions, alpha=alpha)
        pipe.fit(train_df[feature_cols], train_df[target_col])

        train_metrics = evaluate_predictions(train_df[target_col], pipe.predict(train_df[feature_cols]))
        val_metrics = evaluate_predictions(val_df[target_col], pipe.predict(val_df[feature_cols]))

        val_results.append({
            "model": name,
            "train_rmse": train_metrics["rmse"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
        })

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_cfg = (name, use_interactions, alpha)

    # Retrain selected model on combined train + validation data before final test evaluation
    best_name, best_interactions, best_alpha = best_cfg
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    final_model = build_pipeline(use_interactions=best_interactions, alpha=best_alpha)
    final_model.fit(train_val_df[feature_cols], train_val_df[target_col])

    test_preds = final_model.predict(test_df[feature_cols])
    test_metrics = evaluate_predictions(test_df[target_col], test_preds)

    return best_name, final_model, val_results, test_metrics


def export_zone_predictions(
    pickup_model: Pipeline,
    fare_model: Pipeline,
    historical_counts: dict[str, dict[str, dict[str, float]]],
    valid_zones: list[int],
    output_path: Path = PREDICTIONS_PATH,
) -> dict:
    """Precompute and save predictions for every (zone_id, day_of_week, hour) for fast A* lookups."""
    rows = []
    for zone_id in valid_zones:
        for dow in range(7):
            for hour in range(24):
                how = dow * 24 + hour
                rows.append({
                    "PULocationID": zone_id,
                    "day_of_week": dow,
                    "hour": hour,
                    "hour_of_week": how,
                    "is_holiday": 0,
                    "prev_week_pickups": historical_counts[str(zone_id)][str(dow)][str(hour)],
                })

    query_df = pd.DataFrame(rows)
    query_df["time_of_day"] = _hour_to_tod(query_df["hour"])
    query_df["zone_x_tod"] = query_df["PULocationID"].astype(str) + "_" + query_df["time_of_day"]

    feature_cols = ["PULocationID", "hour_of_week", "is_holiday", "prev_week_pickups", "zone_x_tod"]
    pred_pickups = np.clip(pickup_model.predict(query_df[feature_cols]), 0.0, None)
    pred_fares = np.clip(fare_model.predict(query_df[feature_cols]), 0.0, None)

    predictions: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for zone_id, dow, hour, p, f in zip(
        query_df["PULocationID"],
        query_df["day_of_week"],
        query_df["hour"],
        pred_pickups,
        pred_fares,
    ):
        z_key, d_key, h_key = str(zone_id), str(dow), str(hour)
        predictions.setdefault(z_key, {}).setdefault(d_key, {})[h_key] = {
            "pickups": round(float(p), 2),
            "avg_fare": round(float(f), 2),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f)

    print(f"Saved precomputed predictions for {len(valid_zones)} zones to {output_path}")
    return predictions


def historical_pickup_counts(zone_hours: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Average pre-test pickups by zone and hour of week, including zero-pickup hours."""
    mean_pickups = (
        zone_hours.loc[zone_hours["pickup_hour"] < TEST_START]
        .groupby(["PULocationID", "day_of_week", "hour"])["pickup_count"]
        .mean()
    )
    counts: dict[str, dict[str, dict[str, float]]] = {}
    for (zone_id, day, hour), pickups in mean_pickups.items():
        counts.setdefault(str(zone_id), {}).setdefault(str(day), {})[str(hour)] = float(pickups)
    return counts


# ---------------------------------------------------------------------------
# Integration API for search.py
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_predictions(path: Path = PREDICTIONS_PATH) -> dict:
    """Load precomputed zone predictions into memory (cached for O(1) A* lookups)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Predictions file not found at {path}. Run `uv run python regression.py` first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_zone(zone_id: int, day_of_week: int | str, hour: int) -> dict[str, float]:
    """Return predicted pickups, avg_fare, and expected_revenue for a (zone, day, hour)."""
    dow = _normalize_day(day_of_week)
    if not (0 <= int(hour) <= 23):
        raise ValueError(f"hour must be in 0..23, got {hour}")

    preds = load_predictions()
    entry = preds.get(str(int(zone_id)), {}).get(str(dow), {}).get(str(int(hour)))
    if entry is None:
        return {"pickups": 0.0, "avg_fare": 0.0, "expected_revenue": 0.0}

    pickups = float(entry["pickups"])
    avg_fare = float(entry["avg_fare"])
    return {
        "pickups": pickups,
        "avg_fare": avg_fare,
        "expected_revenue": round(pickups * avg_fare, 2),
    }


def predict_pickups(zone_id: int, day_of_week: int | str, hour: int) -> float:
    """Return predicted hourly pickup count for a given zone, day of week, and hour."""
    return predict_zone(zone_id, day_of_week, hour)["pickups"]


def predict_avg_fare(zone_id: int, day_of_week: int | str, hour: int) -> float:
    """Return predicted average fare ($) for rides originating in a given zone, day, and hour."""
    return predict_zone(zone_id, day_of_week, hour)["avg_fare"]


def predict_expected_revenue(zone_id: int, day_of_week: int | str, hour: int) -> float:
    """Return predicted hourly revenue (predicted_pickups * predicted_avg_fare)."""
    return predict_zone(zone_id, day_of_week, hour)["expected_revenue"]


def _print_comparison(title: str, results: list[dict], best_name: str, test_metrics: dict[str, float]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Model':<36} | {'Train RMSE':>10} | {'Val MAE':>8} | {'Val RMSE':>8} | {'Val R2':>7}")
    print("-" * 82)
    for row in results:
        print(
            f"{row['model']:<36} | {row['train_rmse']:>10.3f} | "
            f"{row['val_mae']:>8.3f} | {row['val_rmse']:>8.3f} | {row['val_r2']:>7.4f}"
        )
    print(f"\nSelected Model: {best_name}")
    print(
        f"Test Metrics -> MAE: {test_metrics['mae']:.3f} | "
        f"RMSE: {test_metrics['rmse']:.3f} | R^2: {test_metrics['r2']:.4f}"
    )


def train_and_export() -> None:
    """Run the full preprocessing, training, validation, test evaluation, and export pipeline."""
    valid_zones = load_valid_zones()
    trips = load_and_clean_trips(valid_zones)
    df = build_zone_hour_dataset(trips, valid_zones)

    train_df, val_df, test_df = chronological_split(df)
    print(
        f"Zone-hour rows -> Train: {len(train_df):,} | "
        f"Validation: {len(val_df):,} | Test: {len(test_df):,}"
    )

    # Model 1: Hourly Pickup Demand (trained on full zone-hour grid including 0-pickup hours)
    pickup_name, pickup_model, pickup_val, pickup_test = select_and_train_model(
        train_df, val_df, test_df, target_col="pickup_count"
    )
    _print_comparison("Model 1: Pickup Demand (pickups/hour)", pickup_val, pickup_name, pickup_test)

    # Model 2: Average Fare (trained only on zone-hours where at least 1 pickup occurred)
    fare_train = train_df[train_df["pickup_count"] > 0].copy()
    fare_val = val_df[val_df["pickup_count"] > 0].copy()
    fare_test = test_df[test_df["pickup_count"] > 0].copy()

    fare_name, fare_model, fare_val_res, fare_test_metrics = select_and_train_model(
        fare_train, fare_val, fare_test, target_col="avg_fare"
    )
    _print_comparison("Model 2: Average Fare ($/trip)", fare_val_res, fare_name, fare_test_metrics)

    # Use the full pre-test history, including the first week reserved for the lag feature.
    historical_counts = historical_pickup_counts(df)
    export_zone_predictions(pickup_model, fare_model, historical_counts, valid_zones)
    with HISTORICAL_PICKUPS_PATH.open("w", encoding="utf-8") as f:
        json.dump(historical_counts, f)

    metrics = {
        "test_start": TEST_START.date().isoformat(),
        "test_end_exclusive": DATA_END.date().isoformat(),
        "pickup_demand": {"model": pickup_name, "test_rows": len(test_df), **pickup_test},
        "average_fare": {"model": fare_name, "test_rows": len(fare_test), **fare_test_metrics},
    }
    with MODEL_METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")

    # Quick smoke test of the integration API (e.g., Midtown Manhattan Zone 161, Friday 6 PM)
    load_predictions.cache_clear()
    sample = predict_zone(zone_id=161, day_of_week=4, hour=18)
    print(f"\nSample API check -> Zone 161 (Fri 6 PM): {sample}")


if __name__ == "__main__":
    train_and_export()
