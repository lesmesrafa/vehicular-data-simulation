"""Command line: simulate traffic and write the drive of one vehicle as CSV files."""

import argparse
import tempfile
from pathlib import Path

from vehicle_sim import sumo
from vehicle_sim.csv_session import SessionWriter
from vehicle_sim.vehicle_model import VehicleModel

# The first second of the segment that the replay side looks for in a session.
START_UNIX = 1_488_219_600


def simulate(scenario: sumo.Scenario, folder: Path, start_unix: int = START_UNIX) -> int:
    """Drive the scenario and write its first vehicle into ``folder``; returns the rows written."""
    name = sumo.vehicle_name(1)
    model = VehicleModel()
    with (
        tempfile.TemporaryDirectory(prefix="vehicle-sim-") as work,
        SessionWriter(folder, start_unix) as session,
    ):
        for states in sumo.drive(scenario, Path(work)):
            for signals in model.advance(states[name]):
                session.write(signals)
    return session.rows


def main() -> None:
    parser = argparse.ArgumentParser(prog="vehicle-sim", description=__doc__)
    parser.add_argument("folder", type=Path, help="Where to write the CSV files.")
    parser.add_argument("--minutes", type=float, default=1.0, help="Length of the drive.")
    parser.add_argument("--vehicles", type=int, default=1,
                        help="Vehicles on the road; the first one is written.")  # fmt: skip
    parser.add_argument("--seed", type=int, default=1, help="Same seed, same drive.")
    parser.add_argument("--start-unix", type=int, default=START_UNIX,
                        help="Time of the first sample, in Unix seconds.")  # fmt: skip
    args = parser.parse_args()
    if args.minutes <= 0:
        parser.error("--minutes must be more than 0")
    if not 1 <= args.vehicles <= 100:
        parser.error("--vehicles must be from 1 to 100")
    scenario = sumo.Scenario(vehicles=args.vehicles, seconds=args.minutes * 60, seed=args.seed)
    rows = simulate(scenario, args.folder, args.start_unix)
    print(f"{rows} rows written to {args.folder}")


if __name__ == "__main__":
    main()
