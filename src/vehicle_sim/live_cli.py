"""Simulate vehicles in real time, on the streets of Munich."""

import argparse
import asyncio
import json
import signal
from pathlib import Path

from vehicle_sim import live, sumo


def main() -> None:
    parser = argparse.ArgumentParser(prog="vehicle-sim-live", description=__doc__)
    parser.add_argument("--vehicles", type=int, default=1, help="Vehicles on the road, up to 100.")
    parser.add_argument("--minutes", type=float, default=15.0, help="Length of the run.")
    parser.add_argument("--seed", type=int, default=1, help="Same seed, same drive.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Address to listen on. The default only serves this computer; "
                             "there is no password.")  # fmt: skip
    parser.add_argument("--port", type=int, default=7800, help="Port of the stream.")
    parser.add_argument("--foxglove-port", type=int, default=8765, help="Port for Foxglove.")
    parser.add_argument("--no-foxglove", action="store_true", help="Only the stream.")
    parser.add_argument("--record", type=Path, metavar="FILE.mcap",
                        help="Also save what Foxglove shows.")  # fmt: skip
    parser.add_argument("--sensors", action="store_true",
                        help="Camera and LiDAR on the first vehicle, by Webots.")  # fmt: skip
    parser.add_argument("--unreal", action="store_true",
                        help="Pictures by Unreal Engine, once it connects.")  # fmt: skip
    parser.add_argument("--unreal-port", type=int, default=7830, help="Port for Unreal.")
    parser.add_argument("--webots", type=Path, metavar="FOLDER",
                        help="Where Webots is, if not in the usual place.")  # fmt: skip
    parser.add_argument("--grid", action="store_true",
                        help="A made-up grid and random turns, no real streets.")  # fmt: skip
    args = parser.parse_args()
    if args.minutes <= 0:
        parser.error("--minutes must be more than 0")
    if not 1 <= args.vehicles <= 100:
        parser.error("--vehicles must be from 1 to 100")
    if args.record and args.no_foxglove:
        parser.error("--record needs Foxglove")
    if (args.sensors or args.unreal) and (args.no_foxglove or args.grid):
        parser.error("--sensors and --unreal need Foxglove and the real streets")
    settings = {"vehicles": args.vehicles, "seconds": args.minutes * 60, "seed": args.seed}
    scenario = sumo.Scenario(**settings) if args.grid else sumo.on_place("munich", **settings)
    options = live.LiveOptions(
        host=args.host,
        stream_port=args.port,
        foxglove_port=None if args.no_foxglove else args.foxglove_port,
        recording=args.record,
        sensors=args.sensors,
        unreal_port=args.unreal_port if args.unreal else None,
        webots=args.webots,
    )
    print(f"Stream on {args.host}:{args.port}: send a name, from car-1 to car-{args.vehicles}")
    if not args.no_foxglove:
        print(f"Foxglove: open a connection to ws://{args.host}:{args.foxglove_port}")
    # Stopping it from outside must also stop Webots, as Ctrl+C does.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        report = asyncio.run(live.run(scenario, options))
    except KeyboardInterrupt:
        print("Stopped.")
        return
    print(json.dumps(report.as_dict(), indent=2))


if __name__ == "__main__":
    main()
