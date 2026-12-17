# Cab Search

Cab Search recommends 30 minutes of moves and waits for a Yellow Taxi driver in New York City. It uses predicted hourly pickup demand and fares to plan with A* and evaluates the results against uniform-cost search and a historical-demand greedy baseline.

## Run a route

Install the environment with Python 3.12 and `uv`, then run the planner from the repository root.

```text
uv sync --locked
uv run python main.py --start-zone 78 --start-time "2026-09-25 18:45"
```

The start time is NYC local time. Use `--algorithm ucs` for uniform-cost search or `--pickup-share` to change the default 1% share of zone pickups available to one driver. The project uses pandas, NumPy, scikit-learn, PyArrow, GeoPandas, Pyogrio, and Matplotlib. The notebook kernel is in the development dependencies. Versions are pinned in [uv.lock](uv.lock).

## Reproduce the evaluation

```text
uv run python prepare_data.py
uv run python evaluate.py
```

The August and September 2026 NYC TLC Yellow Taxi records, taxi zone lookup, and shapefiles are included in [data/raw](data/raw). Data preparation writes the five-borough graph, historical pickup averages, model predictions, and held-out model metrics to [data/processed](data/processed). The evaluation runs the three planners on 280 scenarios from September 24–30 and prints the summary.

Open the [linear regression notebook](notebooks/03_linear_regression.ipynb) for held-out model errors and diagnostic plots, or the [planner evaluation notebook](notebooks/04_evaluation.ipynb) for the routing comparison and maps. Run all cells with the project’s Python environment to refresh either notebook.
