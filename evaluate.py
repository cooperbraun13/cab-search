"""Compare the three routing policies on the held-out week."""

import heapq
import json
import math
from datetime import datetime, time, timedelta
from itertools import product
from time import perf_counter

import pandas as pd
from geopandas import GeoDataFrame

from earnings import (
    DEFAULT_PICKUP_SHARE,
    PLANNING_MINUTES,
    PlanStep,
    pickup_probability,
    plan_earnings,
)
from prepare_data import load_zone_shapes
from regression import (
    DATA_END,
    HISTORICAL_PICKUPS_PATH,
    TEST_START,
    aggregate_zone_hours,
    load_and_clean_trips,
    load_predictions,
)
from search import load_graph, rounded_moves


# Two starting zones in each borough, evaluated across every day of the test week.
START_ZONES = (78, 247, 181, 255, 79, 161, 7, 132, 6, 172)
START_TIMES = (time(8, 45), time(12, 15), time(18, 45), time(23, 15))
EXAMPLE_ZONE = 78
EXAMPLE_TIME = datetime(2026, 9, 25, 18, 45)


def greedy_plan(
    graph: dict[int, dict[int, float]],
    historical_pickups: dict,
    start_zone: int,
    start_time: datetime,
) -> tuple[PlanStep, ...]:
    """Take the shortest route to the highest-demand zone that leaves time to wait."""
    moves = rounded_moves(graph)
    frontier = [(0, start_zone)]
    travel_minutes = {start_zone: 0}
    previous_zone = {}

    while frontier:
        minutes, zone = heapq.heappop(frontier)
        if minutes != travel_minutes[zone]:
            continue
        for neighbor, duration in moves[zone]:
            arrival = minutes + duration
            if arrival < PLANNING_MINUTES and arrival < travel_minutes.get(neighbor, math.inf):
                travel_minutes[neighbor] = arrival
                previous_zone[neighbor] = zone
                heapq.heappush(frontier, (arrival, neighbor))

    day, hour = str(start_time.weekday()), str(start_time.hour)

    def target_priority(zone: int) -> tuple[float, int, int]:
        pickups = historical_pickups[str(zone)][day][hour]
        return -pickups, travel_minutes[zone], zone

    target = min(travel_minutes, key=target_priority)
    route = []
    zone = target
    while zone != start_zone:
        previous = previous_zone[zone]
        route.append(PlanStep(previous, zone, travel_minutes[previous], travel_minutes[zone]))
        zone = previous
    route.reverse()

    for minute in range(travel_minutes[target], PLANNING_MINUTES):
        route.append(PlanStep(target, target, minute, minute + 1))
    return tuple(route)


def held_out_rewards(graph: dict[int, dict[int, float]]) -> dict[tuple[int, pd.Timestamp], float]:
    """Estimate one-minute rewards using only observed pickup counts and fares in the test week."""
    trips = load_and_clean_trips(sorted(graph))
    held_out = trips.loc[trips["tpep_pickup_datetime"] >= TEST_START]
    active = aggregate_zone_hours(held_out)
    return {
        (zone, hour): pickup_probability(count, DEFAULT_PICKUP_SHARE) * fare
        for (zone, hour), count, fare in active.itertuples(name=None)
    }


def score_plan(
    steps: tuple[PlanStep, ...], start_time: datetime, rewards: dict[tuple[int, pd.Timestamp], float]
) -> float:
    """Score waiting minutes against the same observed trip data for all policies."""
    earnings = []
    for step in steps:
        if step.from_zone == step.to_zone:
            wait_time = pd.Timestamp(start_time + timedelta(minutes=step.start_minute)).floor("h")
            earnings.append(rewards.get((step.from_zone, wait_time), 0.0))
    return math.fsum(earnings) / PLANNING_MINUTES


def evaluate_scenarios(
    graph: dict[int, dict[int, float]], boroughs: dict[int, str], historical_pickups: dict,
    rewards: dict[tuple[int, pd.Timestamp], float],
) -> tuple[pd.DataFrame, tuple[PlanStep, ...]]:
    rows = []
    example_route = ()
    test_days = pd.date_range(TEST_START, DATA_END, inclusive="left")
    for day, local_time, zone in product(test_days, START_TIMES, START_ZONES):
        start_time = datetime.combine(day.date(), local_time)
        plans = {}
        for algorithm, label in (("astar", "A*"), ("ucs", "UCS")):
            start = perf_counter()
            plan = plan_earnings(graph, zone, start_time, algorithm=algorithm)
            runtime = (perf_counter() - start) * 1_000
            plans[label] = (plan, runtime)

        astar, ucs = plans["A*"][0], plans["UCS"][0]
        if not math.isclose(astar.cost, ucs.cost, rel_tol=1e-10, abs_tol=1e-10):
            raise RuntimeError(f"A* and UCS costs differ for zone {zone} at {start_time}.")
        if zone == EXAMPLE_ZONE and start_time == EXAMPLE_TIME:
            example_route = astar.steps

        scenario = {"start_zone": zone, "borough": boroughs[zone], "start_time": start_time}
        for label, (plan, runtime) in plans.items():
            rows.append({
                **scenario,
                "algorithm": label,
                "ending_zone": plan.steps[-1].to_zone,
                "held_out_earnings_per_minute": score_plan(plan.steps, start_time, rewards),
                "runtime_ms": runtime,
                "states_expanded": plan.expanded_states,
                "planner_cost": plan.cost,
            })

        start = perf_counter()
        greedy = greedy_plan(graph, historical_pickups, zone, start_time)
        greedy_runtime = (perf_counter() - start) * 1_000
        rows.append({
            **scenario,
            "algorithm": "Greedy",
            "ending_zone": greedy[-1].to_zone,
            "held_out_earnings_per_minute": score_plan(greedy, start_time, rewards),
            "runtime_ms": greedy_runtime,
        })
    return pd.DataFrame(rows), example_route


def run_evaluation() -> tuple[pd.DataFrame, GeoDataFrame, tuple[PlanStep, ...]]:
    """Return the scenario results, zone geometry, and example route for display."""
    graph = load_graph()
    zones = load_zone_shapes().to_crs(epsg=32618)
    boroughs = zones.set_index("LocationID")["borough"].to_dict()
    with HISTORICAL_PICKUPS_PATH.open(encoding="utf-8") as file:
        historical_pickups = json.load(file)
    load_predictions()  # Keep input-file loading outside the planner timings.
    rewards = held_out_rewards(graph)
    results, example_route = evaluate_scenarios(graph, boroughs, historical_pickups, rewards)
    return results, zones, example_route


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    return results.groupby("algorithm", sort=False).agg(
        scenarios=("algorithm", "size"),
        mean_held_out_earnings_per_minute=("held_out_earnings_per_minute", "mean"),
        mean_runtime_ms=("runtime_ms", "mean"),
        mean_states_expanded=("states_expanded", "mean"),
    )


def main() -> None:
    results, _, _ = run_evaluation()
    summary = summarize_results(results)
    print(f"A* and UCS matched costs in all {summary.loc['A*', 'scenarios']} scenarios.")
    print(summary.to_string(float_format="{:.4f}".format, na_rep="n/a"))


if __name__ == "__main__":
    main()
