"""Build server-only MuJoCo scenes from a trusted conversion and the upstream X5.

Use python tools/prepare_mujoco.py --models UNPACKED --source Mind2Act-MuJoCo
--output NEW_DIRECTORY. Keep the result on the simulator volume.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
from xml.etree import ElementTree as ET
import zipfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector(values):
    return " ".join(map(str, values))


def section(root, name):
    existing = root.find(name)
    return existing if existing is not None else ET.SubElement(root, name)


def add_robot(root, robot, cooked):
    """Append the fixed-base X5 trees in station coordinates, sharing convex hulls."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    world = root.find("worldbody")
    assets = section(root, "asset")
    actuators = section(root, "actuator")
    radians = root.find("compiler") is not None and root.find("compiler").get("angle") == "radian"

    def collider(body, part, i, vertices, **kwargs):
        name = f"x5_{part}_{i}"
        if side == "left":
            ET.SubElement(assets, "mesh", name=name, inertia="convex", vertex=vector(np.ravel(vertices)))
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            name=f"{side}_{part}_{i}",
            mesh=name,
            contype=mask,
            conaffinity=affinity,
            condim="4",
            solref=".003 1",
            friction=".9 .003 .0001",
            **kwargs,
        )

    for side in ("left", "right"):
        mask, affinity = ("16", "47") if side == "left" else ("32", "31")
        base = np.asarray(robot["station"]["base_links"][side])
        quat = np.roll(Rotation.from_matrix(base[:3, :3]).as_quat(), 1)
        bodies = [ET.SubElement(world, "body", name=side + "_base_link", pos=vector(base[:3, 3]), quat=vector(quat))]
        for j in range(9):
            part = f"link{j}" if j else "base_link"
            props = robot["usd_bodies"][part]
            name = f"{side}_{part}"
            if j:
                joint = robot["joints"][f"joint{j}"]
                drive = joint["runtime"]
                bounds = np.array([drive["limitLow"], drive["limitHigh"]])
                if j <= 6 and not radians:
                    bounds = np.rad2deg(bounds)
                body = ET.SubElement(
                    bodies[min(j - 1, 6)],
                    "body",
                    name=name,
                    gravcomp="1",
                    pos=vector(joint["physics:localPos0"]),
                    quat=vector(joint["physics:localRot0"]) if j != 8 else "1 0 0 0",
                )
                bodies.append(body)
                ET.SubElement(
                    body,
                    "joint",
                    name=name,
                    type="slide" if j > 6 else "hinge",
                    axis=vector(joint["axis_child"]),
                    limited="true",
                    range=vector(bounds),
                    armature=str(drive["armature"]),
                    damping=str(drive["viscousFrictionCoefficient"]),
                    frictionloss=str(drive["dynamicFrictionEffort"]),
                    solreflimit=".003 1",
                )
                limit = drive["driveMaxForce"]
                ET.SubElement(
                    actuators,
                    "position",
                    joint=name,
                    name=name,
                    kp=str(drive["driveStiffness"]),
                    kv=str(drive["driveDamping"]),
                    forcelimited="true",
                    forcerange=vector([-limit, limit]),
                )
            ET.SubElement(
                bodies[j],
                "inertial",
                mass=str(props["physics:mass"]),
                pos=vector(props["physics:centerOfMass"]),
                quat=vector(props["physics:principalAxes"]),
                diaginertia=vector(props["physics:diagonalInertia"]),
            )
            hulls = [cooked[str(j)]] if j >= 6 else [h["vertices"] for h in props["hulls"]]
            for i, hull in enumerate(hulls):
                collider(bodies[j], part, i, hull)
        parent = bodies[6]
        for part in ("camera_base", "camera"):
            mount = robot["camera"][part]
            parent = ET.SubElement(
                parent,
                "body",
                name=side + "_" + part,
                pos=vector(mount["pos"]),
                quat=vector(mount["quat"]),
                gravcomp="1",
            )
            com, pose = mount["com"], mount["pose"]
            ET.SubElement(
                parent,
                "inertial",
                mass=str(mount["mass"]),
                pos=vector(com[4:]),
                quat=vector(np.roll(com[:4], 1)),
                diaginertia=vector(mount["inertia"]),
            )
            collider(parent, part, 0, mount["vertices"], pos=vector(pose[4:]), quat=vector(np.roll(pose[:4], 1)))


def integrate_clock(root):
    """Use implicit velocity integration for the X5 drives and integer SDK tick ratios."""
    option = section(root, "option")
    dt = float(option.get("timestep", ".002"))
    if dt == 0.002:
        dt = 1 / 600
        option.set("timestep", str(dt))
    if abs(round(1 / (120 * dt)) * dt * 120 - 1) > 1e-9:
        raise ValueError("Model timestep does not divide the 120 Hz SDK clock")
    if option.get("integrator", "Euler") == "Euler":
        option.set("integrator", "implicitfast")


def prepare(models, source, output):
    import mujoco
    import numpy as np

    if mujoco.mj_versionString() != "4.2.0" or mujoco.__version__ != "4.2.0":
        raise RuntimeError("Requires MuJoCo 4.2.0")
    if output.exists():
        raise FileExistsError(output)
    upstream = source / "mind2act_mujoco"
    robot = json.loads((upstream / "core/x5.json").read_bytes())
    with zipfile.ZipFile(upstream / "data/frozen.zip") as archive:
        cooked = dict(np.load(io.BytesIO(archive.read("wx_cooked.npz")), allow_pickle=False))
    manifest = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        for key, entry in json.loads((models / "metrics.json").read_bytes()).items():
            instance = entry["instance"]
            if not key or Path(key).name != key or key in (".", "..") or instance in manifest:
                raise ValueError("Invalid or duplicate conversion key")
            folder = Path(tmp) / key
            shutil.copytree(models / "models" / key, folder)
            xml = folder / "model.xml"
            if digest(xml) != entry["xml_sha"]:
                raise ValueError(f"Stale MJCF for {key}")
            root = ET.parse(xml).getroot()
            for node in root.iter():
                if node.get("file"):
                    asset = (folder / node.get("file")).resolve(strict=True)
                    if asset.parent != folder.resolve() or not digest(asset).startswith(asset.stem):
                        raise ValueError(f"Invalid content-addressed asset for {key}")
            integrate_clock(root)
            add_robot(root, robot, cooked)
            ET.ElementTree(root).write(xml, encoding="utf-8")
            model = mujoco.MjModel.from_xml_path(str(xml))
            for side in ("left", "right"):
                for j in range(1, 9):
                    model.actuator(f"{side}_link{j}")
            manifest[instance] = dict(
                key=key,
                spec_sha256=entry["spec_sha256"],
                files={p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*") if p.is_file()},
            )
        if not manifest:
            raise ValueError("Empty conversion index")
        (Path(tmp) / "index.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        Path(tmp).chmod(0o755)
        Path(tmp).rename(output)
    print(f"Compiled {len(manifest)} dual-arm models with MuJoCo {mujoco.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
