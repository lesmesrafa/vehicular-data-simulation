"""Write the VSS catalogue that the simulator reads.

    git clone --branch v6.1 https://github.com/COVESA/vehicle_signal_specification
    uvx --from vss-tools vspec export json -u spec/units.yaml -q spec/quantities.yaml \\
        -s spec/VehicleSignalSpecification.vspec -o vss.json   # inside that folder
    uv run python tools/make_vss.py vss.json
"""

import gzip
import json
import sys
from pathlib import Path

TARGET = Path(__file__).parents[1] / "src/vehicle_sim/vss/catalogue.json.gz"
KEPT = ("type", "datatype", "unit", "min", "max", "allowed", "default", "description")


def leaves(path: str, node: dict) -> dict[str, dict]:
    if node["type"] != "branch":
        return {path: {key: node[key] for key in KEPT if key in node}}
    found = {}
    for name, child in node.get("children", {}).items():
        found |= leaves(f"{path}.{name}", child)
    return found


def main() -> None:
    tree = json.loads(Path(sys.argv[1]).read_text())
    found = leaves("Vehicle", tree["Vehicle"])
    text = json.dumps(found, separators=(",", ":"), ensure_ascii=False)
    TARGET.write_bytes(gzip.compress(text.encode(), mtime=0))
    print(f"{len(found)} signals in {TARGET}")


if __name__ == "__main__":
    main()
