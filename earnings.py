import heapq
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from regression import predict_zone


PLANNING_MINUTES = 30
DEFAULT_PICKUP_SHARE = 0.01


@dataclass(frozen=True)
class PlanStep:
    from_zone: int
    to_zone: int
    start_minute: int
    end_minute: int
    expected_earnings: float


@dataclass(frozen=True)
class EarningsPlan:
    steps: tuple[PlanStep, ...]
    expected_earnings: float
    cost: float
    expanded_states: int


def pickup_probability(pickups_per_hour: float, pickup_share: float) -> float:
    """Estimate the chance of at least one pickup in a minute under Poisson arrivals."""
    rate_per_minute = pickups_per_hour * pickup_share / 60
    return -math.expm1(-rate_per_minute)


def _wait_rewards(
    graph: dict[int, dict[int, float]], start_time: datetime, pickup_share: float
) -> list[dict[int, float]]:
    hourly_rewards = {}
    rewards_by_minute = []
    for minute in range(PLANNING_MINUTES):
        time = start_time + timedelta(minutes=minute)
        hour = time.weekday(), time.hour
        if hour not in hourly_rewards:
            rewards = {}
            for zone in graph:
                prediction = predict_zone(zone, *hour)
                probability = pickup_probability(prediction["pickups"], pickup_share)
                rewards[zone] = probability * prediction["avg_fare"]
            hourly_rewards[hour] = rewards
        rewards_by_minute.append(hourly_rewards[hour])
    return rewards_by_minute


def plan_earnings(
    graph: dict[int, dict[int, float]],
    start_zone: int,
    start_time: datetime,
    *,
    pickup_share: float = DEFAULT_PICKUP_SHARE,
    algorithm: Literal["astar", "ucs"] = "astar",
) -> EarningsPlan:
    """Maximize modeled earnings over 30 minutes, ending in any reachable zone."""
    if start_zone not in graph:
        raise ValueError(f"Unknown NYC taxi zone {start_zone}.")
    if start_time.tzinfo is not None or start_time.second or start_time.microsecond:
        raise ValueError("Use NYC local time at minute precision.")
    if not 0 <= pickup_share <= 1:
        raise ValueError("Pickup share must be between 0 and 1.")
    if algorithm not in {"astar", "ucs"}:
        raise ValueError("Algorithm must be astar or ucs.")

    wait_rewards = _wait_rewards(graph, start_time, pickup_share)
    best_wait_by_minute = [max(rewards.values()) for rewards in wait_rewards]
    # Every completed plan pays the same 30-minute time charge before subtracting earnings.
    rate_bound = max(best_wait_by_minute)

    remaining_bound = [0.0] * (PLANNING_MINUTES + 1)
    if algorithm == "astar":
        for minute in reversed(range(PLANNING_MINUTES)):
            best_cost_this_minute = rate_bound - best_wait_by_minute[minute]
            remaining_bound[minute] = remaining_bound[minute + 1] + best_cost_this_minute

    def heuristic(zone: int, minute: int) -> float:
        if algorithm == "ucs" or minute == PLANNING_MINUTES:
            return 0.0
        # Earn at most the current zone's wait reward now and the best zone's reward
        # each minute after that, even if those zones cannot be reached in time.
        return (rate_bound - wait_rewards[minute][zone]) + remaining_bound[minute + 1]

    moves = {
        zone: [(neighbor, math.ceil(duration)) for neighbor, duration in neighbors.items()]
        for zone, neighbors in graph.items()
    }
    start = (start_zone, 0)
    frontier = [(heuristic(*start), 0.0, start)]
    best_cost = {start: 0.0}
    previous = {}
    expanded = 0

    while frontier:
        _, cost, state = heapq.heappop(frontier)
        if cost != best_cost[state]:
            continue

        zone, minute = state
        if minute == PLANNING_MINUTES:
            steps = []
            while state != start:
                parent, earnings = previous[state]
                steps.append(PlanStep(parent[0], state[0], parent[1], state[1], earnings))
                state = parent
            steps.reverse()
            return EarningsPlan(
                steps=tuple(steps),
                expected_earnings=math.fsum(step.expected_earnings for step in steps),
                cost=cost,
                expanded_states=expanded,
            )

        expanded += 1
        for next_zone, duration in [(zone, 1), *moves[zone]]:
            end_minute = minute + duration
            if end_minute > PLANNING_MINUTES:
                continue

            earnings = wait_rewards[minute][zone] if next_zone == zone else 0.0
            next_state = (next_zone, end_minute)
            next_cost = cost + (rate_bound * duration - earnings)
            if next_cost < best_cost.get(next_state, math.inf):
                best_cost[next_state] = next_cost
                previous[next_state] = state, earnings
                heapq.heappush(frontier, (next_cost + heuristic(*next_state), next_cost, next_state))

    raise RuntimeError("No plan spans the full horizon.")
