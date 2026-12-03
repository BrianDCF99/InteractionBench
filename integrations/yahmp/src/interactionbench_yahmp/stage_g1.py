"""Stage the mjlab 1.2 G1 model for the released YAHMP simulation demo."""

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

from interactionbench.api import InteractionBenchError

# Armatures and effort limits come from mjlab 1.2's G1 actuator definitions.
MOTORS = (
    (0.01017752004132231, 88, ("hip_pitch", "hip_yaw", "waist_yaw")),
    (0.025101924999999997, 139, ("hip_roll", "knee")),
    (0.00721945, 50, ("ankle_pitch", "ankle_roll", "waist_pitch", "waist_roll")),
    (0.003609725, 25, ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")),
    (0.00425, 5, ("wrist_pitch", "wrist_yaw")),
)


def stage(source: Path, target: Path) -> Path:
    model = ET.parse(source / "g1.xml")
    joints = model.findall("./worldbody//joint")
    if len(joints) != 29 or model.find("actuator") is not None:
        raise InteractionBenchError("Expected the unactuated G1 MJCF from mjlab 1.2")
    actuator = ET.SubElement(model.getroot(), "actuator")
    for joint in joints:
        name = joint.attrib["name"]
        channel = name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")
        for armature, limit, channels in MOTORS:
            if channel in channels:
                joint.set("armature", str(armature))
                ET.SubElement(
                    actuator,
                    "motor",
                    name=name,
                    joint=name,
                    forcelimited="true",
                    forcerange=f"-{limit} {limit}",
                )
                break
        else:
            raise InteractionBenchError(f"Unsupported G1 joint {name!r}")

    # Keep body collisions and the stock foot capsules used by the demo.
    for geom in model.findall("./worldbody//geom"):
        group = geom.get("class")
        if group not in {"collision", "foot_capsule"}:
            continue
        geom.attrib.update(contype="2", conaffinity="5", condim="1")
        if group == "foot_capsule":
            geom.attrib.update(condim="3", priority="1", friction="0.6 0.005 0.0001")
        if geom.get("name") == "right_hand_collision":
            geom.attrib.update(condim="3", friction="0.5 0.005 0.0001")

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary)
        shutil.copytree(source / "assets", staging / "assets")
        ET.indent(model)
        model.write(staging / "g1.xml", encoding="utf-8")
        target.mkdir()
        (staging / "assets").rename(target / "assets")
        (staging / "g1.xml").rename(target / "g1.xml")
    return target / "g1.xml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="mjlab G1 xmls directory")
    parser.add_argument("target", type=Path, help="New model bundle directory")
    args = parser.parse_args()
    try:
        print(stage(args.source, args.target))
    except (InteractionBenchError, KeyError, OSError, ET.ParseError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
