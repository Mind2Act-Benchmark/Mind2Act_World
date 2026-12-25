"""Complete procedural hardware and inventory from the validated episode before compilation."""

from copy import deepcopy
from xml.etree import ElementTree as ET

import numpy as np


def vec(values):
    return " ".join(str(float(v)) for v in values)


def stock(root, setup):
    """Expand the short upstream supply to every food listed by the original schedule."""
    world = root.find("worldbody")
    templates = {}
    for body in list(world.findall("body")):
        name = body.get("name", "")
        kind, _, index = name.rpartition("_")
        if index.isdigit() and not kind.startswith(("kt", "left", "right")):
            templates[kind] = body
            world.remove(body)
    for i, item in enumerate(setup["items"]):
        kind = item["kind"]
        body = deepcopy(templates[kind])
        old = body.get("name")
        body.set("pos", vec(item["source_xyz"]))
        for child in body.iter():
            if child.get("name"):
                child.set("name", child.get("name").replace(old, f"{kind}_{i}"))
        world.append(body)
    supply = setup["supply_spec"]
    start = supply.get("upstream_min_x", -1.7)
    end = 1.7 + supply["budget_s"] * supply["belt_speed_m_s"]
    belt = world.find("body[@name='kt_belt']")
    belt.set("pos", vec([(start + end) / 2, setup["belt_y_m"], 0.85]))
    belt.find("geom[@name='kt_surface']").set("size", vec([(end - start) / 2, setup["belt_width_m"] / 2, 0.008]))


def board_hardware(root):
    from mind2act_eval.robot.cp09_pad_geometry import descriptor

    for row in descriptor()["pads"]:
        side = row["path"].split("/")[2][5:].lower()
        name = side + "_" + row["path"].split("/")[-2]
        parent = root.find(f".//body[@name='{name}']")
        link = parent.find("geom")
        ET.SubElement(
            parent,
            "geom",
            name=name + "_pad",
            type="box",
            pos=vec(row["translate"]),
            size=vec(np.array(row["scale"]) / 2),
            friction="2 .003 .0001",
            mass="0",
            margin=".0001",
            gap=".0001",
            contype=link.get("contype", "16"),
            conaffinity=link.get("conaffinity", "47"),
        )
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    for b in root.findall("worldbody/body"):
        name = b.get("name", "")
        if name in ("board", "eraser") or name.startswith(("cap", "pen")):
            parents = ["world", "left_link6", "right_link6"]
            if name == "board":
                parents.append("machine")
            if name.startswith("cap"):
                parent = "pen" + name[3:]
                slider = name + "_guide"
                parents.extend((parent, slider))
                marker = root.find(f"worldbody/body[@name='{parent}']")
                guide = ET.SubElement(marker, "body", name=slider)
                ET.SubElement(guide, "inertial", mass=".0001", pos="0 0 0", diaginertia=".00000001 .00000001 .00000001")
                ET.SubElement(
                    guide,
                    "joint",
                    name=slider,
                    type="slide",
                    axis="0 0 1",
                    limited="true",
                    range="-.006 .001",
                    damping=".01",
                )
            for parent in parents:
                ET.SubElement(
                    equality,
                    "weld",
                    name=f"{name}_to_{parent}",
                    body1=parent,
                    body2=name,
                    active="false",
                    solref=".006 1",
                    torquescale=".06",
                )


def compile_episode(xml, spec):
    import mujoco as mj

    if spec.task_id not in {"CP01", "CP02", "CP09", "M1"}:
        return mj.MjModel.from_xml_path(str(xml))
    root = ET.parse(xml).getroot()
    for node in root.iter():
        if node.get("file"):
            node.set("file", str(xml.parent / node.get("file")))
    if spec.task_id == "CP01":
        stock(root, spec.config["native_inputs"]["setup"])
    elif spec.task_id == "CP02":
        world = root.find("worldbody")
        for key, pos in spec.config["native_inputs"]["manifest"]["v4"]["buttons"].items():
            if world.find(f"body[@name='kt_{key}']") is None:
                button = deepcopy(world.find("body[@name='kt_Start']"))
                for node in button.iter():
                    if node.get("name"):
                        node.set("name", node.get("name").replace("kt_Start", "kt_" + key))
                button.set("pos", vec(np.asarray(pos) + [0, 0, 0.015]))
                world.append(button)
    elif spec.task_id == "M1":
        for body in root.findall("worldbody/body"):
            if body.get("name", "").startswith(("carrier_", "workpiece_", "cover_")) and body.find("freejoint") is None:
                body.set("mocap", "true")
    else:
        board_hardware(root)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
