import argparse
from datetime import datetime, timedelta
from itertools import groupby
from math import fsum

from earnings import DEFAULT_PICKUP_SHARE, PLANNING_MINUTES, plan_earnings
from search import load_graph


def parse_start_time(value: str) -> datetime:
    try:
        return datetime.strptime(value.replace("T", " "), "%Y-%m-%d %H:%M")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use NYC local time in YYYY-MM-DD HH:MM format") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan 30 minutes of NYC taxi moves and waits.")
    parser.add_argument("--start-zone", type=int, required=True, help="starting NYC taxi zone ID")
    parser.add_argument("--start-time", type=parse_start_time, required=True, help="NYC local time (YYYY-MM-DD HH:MM)")
    parser.add_argument("--algorithm", choices=("astar", "ucs"), default="astar")
    parser.add_argument(
        "--pickup-share", type=float, default=DEFAULT_PICKUP_SHARE,
        help="share of zone pickups available to one driver, from 0 to 1 (default: 0.01)",
    )
    args = parser.parse_args()

    try:
        plan = plan_earnings(
            load_graph(), args.start_zone, args.start_time,
            pickup_share=args.pickup_share, algorithm=args.algorithm,
        )
    except (ValueError, FileNotFoundError, OverflowError) as exc:
        parser.error(str(exc))

    algorithm = "A*" if args.algorithm == "astar" else "UCS"
    print(f"{algorithm} plan from zone {args.start_zone} on {args.start_time:%Y-%m-%d} (NYC local time)")
    for (from_zone, to_zone), consecutive in groupby(plan.steps, key=lambda step: (step.from_zone, step.to_zone)):
        steps = list(consecutive)
        start_minute, end_minute = steps[0].start_minute, steps[-1].end_minute
        start = args.start_time + timedelta(minutes=start_minute)
        end = args.start_time + timedelta(minutes=end_minute)
        if from_zone == to_zone:
            action = f"Wait in zone {from_zone} ({end_minute - start_minute} min)"
        else:
            action = f"Move from zone {from_zone} to {to_zone}"
        earnings = fsum(step.expected_earnings or 0.0 for step in steps)
        print(f"{start:%H:%M}-{end:%H:%M}  {action}  (${earnings:.2f})")

    print(f"\nModeled earnings over {PLANNING_MINUTES} minutes: ${plan.expected_earnings:.2f}")
    print(f"Pickup share: {args.pickup_share:.2%} | States expanded: {plan.expanded_states}")


if __name__ == "__main__":
    main()
