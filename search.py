"""Load the weighted taxi-zone graph and convert travel times to whole minutes."""

import json
import math

from regression import ZONE_GRAPH_PATH


def load_graph() -> dict[int, dict[int, float]]:
    with ZONE_GRAPH_PATH.open(encoding="utf-8") as file:
        graph = json.load(file)
    return {
        int(zone): {int(neighbor): float(minutes) for neighbor, minutes in neighbors.items()}
        for zone, neighbors in graph.items()
    }


def rounded_moves(graph: dict[int, dict[int, float]]) -> dict[int, list[tuple[int, int]]]:
    """Use the same whole-minute travel durations for every policy."""
    return {
        zone: [(neighbor, math.ceil(duration)) for neighbor, duration in neighbors.items()]
        for zone, neighbors in graph.items()
    }
