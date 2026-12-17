from collections.abc import Iterator
from datetime import datetime, timedelta

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from earnings import PlanStep
from regression import predict_zone


WATER = "#eef3f7"
INK = "#192b3d"


def prediction_maps(zones: gpd.GeoDataFrame, start_time: datetime) -> Iterator[Figure]:
    hour = start_time.replace(minute=0)
    next_hour = hour + timedelta(hours=1)
    predictions = [predict_zone(zone, hour.weekday(), hour.hour) for zone in zones["LocationID"]]
    for key, title, unit, palette in (
        ("pickups", "Predicted taxi pickup demand", "Pickups per zone-hour", "viridis"),
        ("avg_fare", "Predicted average taxi fare", "Fare per trip (USD)", "magma"),
    ):
        fig, ax = plt.subplots(figsize=(6.5, 6.5), facecolor=WATER, layout="constrained")
        zones.assign(value=[prediction[key] for prediction in predictions]).plot(
            column="value", ax=ax, cmap=palette, linewidth=0.3, edgecolor="#eff3f6",
            legend=True, legend_kwds={"label": unit, "shrink": 0.65},
        )
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=22)
        ax.text(
            0, 1, f"Typical {hour:%A}, {hour:%H:%M} to {next_hour:%H:%M} NYC local time",
            transform=ax.transAxes, color=INK, fontsize=10, va="bottom",
        )
        ax.set_axis_off()
        yield fig


def route_map(zones: gpd.GeoDataFrame, route: tuple[PlanStep, ...], start_time: datetime) -> Figure:
    zone_index = zones.set_index("LocationID")
    origin = route[0].from_zone
    moves = [step for step in route if step.from_zone != step.to_zone]
    visited = [origin, *(step.to_zone for step in moves)]
    destination = visited[-1]
    route_zones = zone_index.loc[list(dict.fromkeys(visited))]
    points = route_zones.geometry.representative_point()

    fig, ax = plt.subplots(figsize=(7, 6), facecolor=WATER, layout="constrained")
    zones.plot(ax=ax, color="#f8fafb", edgecolor="#bccad3", linewidth=0.6)
    route_zones.plot(ax=ax, color="#bbdfdb", edgecolor="#6b9d9b", linewidth=0.9)
    for step in moves:
        start, end = points[step.from_zone], points[step.to_zone]
        ax.annotate(
            "", xy=(end.x, end.y), xytext=(start.x, start.y),
            arrowprops={"arrowstyle": "-|>", "color": "#075e62", "lw": 2.6, "shrinkA": 7, "shrinkB": 7},
        )
    for zone, point in points.items():
        ax.scatter(point.x, point.y, s=44, color="#075e62", edgecolor="white", zorder=5)
        ax.annotate(
            f"{zone}  {route_zones.loc[zone, 'zone']}", xy=(point.x, point.y),
            xytext=(8, 8), textcoords="offset points", color=INK, fontsize=9, zorder=6,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#b6c8d1"},
        )

    left, bottom, right, top = route_zones.total_bounds
    padding = 0.20 * max(right - left, top - bottom)
    ax.set_xlim(left - padding, right + padding)
    ax.set_ylim(bottom - padding, top + padding)
    end_time = start_time + timedelta(minutes=route[-1].end_minute)
    moves_minutes = sum(step.end_minute - step.start_minute for step in moves)
    wait_minutes = route[-1].end_minute - moves_minutes
    ax.set_title("Example A* taxi plan", loc="left", color=INK, weight="bold", pad=22)
    ax.text(
        0, 1, f"{start_time:%b %d, %Y}  |  {start_time:%H:%M} to {end_time:%H:%M} NYC local time",
        transform=ax.transAxes, color=INK, fontsize=10, va="bottom",
    )
    ax.text(
        0, -0.025,
        f"Zone {origin} to zone {destination}  |  {moves_minutes} min moving, {wait_minutes} min waiting\n"
        "Arrows connect representative points within taxi zones.",
        transform=ax.transAxes, color=INK, fontsize=9, va="top",
    )
    ax.set_axis_off()
    return fig
