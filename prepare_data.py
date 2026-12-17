import json
from itertools import combinations
from statistics import median

import geopandas as gpd
import pandas as pd

from regression import (
    DATA_START,
    RAW_DATA_DIR,
    TEST_START,
    TRIP_FILES,
    ZONE_GRAPH_PATH,
    load_valid_zones,
    train_and_export,
)


def load_zone_shapes() -> gpd.GeoDataFrame:
    zones = gpd.read_file(RAW_DATA_DIR / "taxi_zones" / "taxi_zones.shp")
    return zones.loc[zones["LocationID"].isin(load_valid_zones())].copy()


def build_adjacency(projected_zones: gpd.GeoDataFrame) -> dict[int, list[int]]:
    """Connect zone polygons within 10 meters of one another."""
    polygons = list(projected_zones[["LocationID", "geometry"]].itertuples(index=False, name=None))
    adjacency = {zone_id: [] for zone_id, _ in polygons}
    for (zone, shape), (neighbor, neighbor_shape) in combinations(polygons, 2):
        if shape.distance(neighbor_shape) <= 10:
            adjacency[zone].append(neighbor)
            adjacency[neighbor].append(zone)
    return adjacency


def load_pretest_travel_trips(valid_zones: list[int]) -> pd.DataFrame:
    """Load completed pre-test trips between distinct NYC taxi zones."""
    columns = ["PULocationID", "DOLocationID", "tpep_pickup_datetime", "tpep_dropoff_datetime"]
    trips = pd.concat([pd.read_parquet(path, columns=columns) for path in TRIP_FILES], ignore_index=True)
    pickup_time = trips["tpep_pickup_datetime"]
    dropoff_time = trips["tpep_dropoff_datetime"]
    duration = (dropoff_time - pickup_time).dt.total_seconds() / 60
    valid = (
        (pickup_time >= DATA_START)
        & (dropoff_time < TEST_START)
        & (duration > 1)
        & (duration <= 120)
        & trips["PULocationID"].isin(valid_zones)
        & trips["DOLocationID"].isin(valid_zones)
        & (trips["PULocationID"] != trips["DOLocationID"])
    )
    return trips.loc[valid, columns].assign(trip_duration=duration.loc[valid])


def summarize_travel_times(trips: pd.DataFrame) -> pd.DataFrame:
    """Calculate median duration and sample size for each observed zone pair."""
    return trips.groupby(["PULocationID", "DOLocationID"])["trip_duration"].agg(
        travel_time="median", trip_count="count"
    )


def weight_zone_graph(adjacency: dict[int, list[int]], travel_times: dict[tuple[int, int], float]) -> dict:
    """Weight each edge using its median, the reverse median, or the graph-wide median."""
    known_edge_times = [
        round(travel_times[zone, neighbor], 2)
        for zone, neighbors in adjacency.items()
        for neighbor in neighbors
        if (zone, neighbor) in travel_times
    ]
    default_time = median(known_edge_times)
    graph = {}
    for zone, neighbors in adjacency.items():
        graph[zone] = {}
        for neighbor in neighbors:
            minutes = travel_times.get((zone, neighbor), travel_times.get((neighbor, zone), default_time))
            graph[zone][neighbor] = round(minutes, 2)
    return graph


def main() -> None:
    zones = load_zone_shapes().to_crs(epsg=32618)
    adjacency = build_adjacency(zones)
    trips = load_pretest_travel_trips(list(adjacency))
    travel_times = summarize_travel_times(trips)
    supported_times = travel_times.loc[travel_times["trip_count"] >= 5, "travel_time"].to_dict()
    graph = weight_zone_graph(adjacency, supported_times)

    ZONE_GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    ZONE_GRAPH_PATH.write_text(json.dumps(graph, indent=4), encoding="utf-8")
    print(f"Saved the {len(graph)}-zone graph using trips completed before {TEST_START.date()}.")
    train_and_export()


if __name__ == "__main__":
    main()
