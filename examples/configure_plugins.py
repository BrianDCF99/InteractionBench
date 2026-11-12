"""Make an example experiment that uses installed controller and retargeter plugins."""

import sys
from pathlib import Path

from interactionbench.demo import make_demo
from interactionbench.files import read_json, write_json


def main(directory: Path) -> None:
    tracking = make_demo(directory)
    config = read_json(tracking)
    config.pop("reference")
    config["source"] = "angles.json"
    config["retargeter"] = {"name": "named_angles"}
    write_json(
        tracking.parent / "angles.json",
        {
            "times_ns": [0, 500_000_000, 2_000_000_000],
            "actors": {
                "left": [{"shoulder": -0.5}, {"shoulder": 0.6}, {"shoulder": 0.0}],
                "right": [{"shoulder": 0.5}, {"shoulder": -0.6}, {"shoulder": 0.0}],
            },
        },
    )
    write_json(tracking.parent / "retarget.json", config)
    config["controller"] = {"name": "centering"}
    write_json(tracking.parent / "center.json", config)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
