"""Kitchen mechanisms. The selected package builds each station and owns its timeline."""

import re
from importlib import import_module

from mind2act_eval.contracts import BuildContext
import numpy as np
from pxr import Gf, UsdGeom
import mujoco as mj

from .physics import Body
from .rigids import Runtime, LiveScene


def mirror(sim, paths):
    """Some native sensors read live USD bounds rather than the body view."""
    ops = {}
    for path in paths:
        body = sim.model.body(sim.paths[path]).id
        xf = UsdGeom.Xformable(sim.stage.GetPrimAtPath(path))
        matrix = np.array(xf.GetLocalTransformation()).T
        xf.ClearXformOpOrder()
        ops[body] = (xf.AddTransformOp(opSuffix="mujoco"), np.linalg.inv(sim.initial[body]) @ matrix)
    sim.usd_motion = tuple(paths)
    sim.dynamic_roots += tuple(paths)

    def update():
        transforms = sim.transforms()
        for body, (op, local) in ops.items():
            op.Set(Gf.Matrix4d((transforms[body] @ local).T.tolist()))

    update()
    sim.after_physics = update


def proxy_bodies(sim):
    known = set(sim.paths.values())
    for i in range(1, sim.model.nbody):
        name = sim.model.body(i).name
        if name and name not in known:
            sim.bind("/World/Proxies/" + name, name)
    if not all(sim.model.body(i).name for i in range(1, sim.model.nbody)):
        sim.paths["/World/Proxies/Static"] = ""


class MiddleRail(Body):
    """The MJCF uses one prismatic joint. The telescoping stage has half its travel."""

    def get_world_pose(self):
        p, q = super().get_world_pose()
        p[1] = 0.0325 + 0.5 * p[1]
        return p, q

    def get_linear_velocity(self):
        return super().get_linear_velocity() * 0.5

    def apply_forces_and_torques_at_pos(self, *, forces, is_global):
        super().apply_forces_and_torques_at_pos(forces=0.5 * forces, is_global=is_global)


def kitchen(spec, ctx):
    sdk = import_module("mind2act_eval.tasks." + spec.task_id + ".scene")
    sim = ctx.sim
    task = spec.task_id
    m, d = sim.model, sim.data
    foods = [m.body(i).name for i in range(m.nbody) if re.fullmatch(r".+_\d+", m.body(i).name)]

    def resolve(path, name):
        if task == "CP01":
            i = int(name.removeprefix("Tray"))
            j = i - len(foods)
            body = foods[i] if j < 0 else "kt_mealtray" + (str(j) if spec.difficulty != "easy" else "")
        elif task == "CP02":
            body = {
                "Cake": "kt_cake",
                "PropLid": "kt_open",
                "PropCover": "kt_cover",
                "PropStartButton": "kt_Start",
                "PropStopButton": "kt_Stop",
            }.get(name, path.rsplit("/", 1)[-1])
        elif task == "CP03":
            body = name.replace("Source", "kt_dish").replace("Preloaded", "kt_loaded").replace("Control", "kt_")
        else:
            from mind2act_eval.tasks.CP04.mechanism.observer import IDS

            match = re.search(r"/LooseFood(\d+)/Piece(\d+)", path)
            if match:
                body = f"bit_{IDS[int(match[1])]}_{match[2]}"
            elif name.startswith(("jar", "cap")):
                body = name[:3] + "_" + IDS[int(name[3:])]
            elif name == "middle_rails":
                return MiddleRail(sim, "kt_drawer")
            else:
                body = dict(drawer="kt_drawer", power_plunger="kt_power", thermal_knob="kt_knob", pot_lid="kt_potlid")[
                    name
                ]
        return sim.bind(path, body)

    def prepare():
        if task == "CP01":
            sim.bind("/World/BeltContactSurface", "kt_belt")
            sim.dynamic_roots = ("/World/ReferenceOrders",)
        if task == "CP02":
            sim.dynamic_roots = ("/World/CP02V1/Source", "/World/CP02V1/Cake/Demonstration")
        if task == "CP03":
            sim.dynamic_roots = ("/World/DishLoading/Carriage",)
            sim.bind("/World/DishLoading/Carriage", "kt_carriage")
            sim.usd_motion = sim.dynamic_roots
        if task == "CP04":
            sim.bind("/World/Cooking/CapTray", "kt_caps")
            sim.bind("/World/Cooking/PotCollision", "kt_pot")
            sim.dynamic_roots = ("/World/Cooking/Display", "/World/Cooking/Recipe")
        proxy_bodies(sim)
        sim.set_colliders()

    runtime = Runtime(spec, ctx, resolve, prepare)
    sim.world = runtime
    with runtime.imports():
        if task == "CP04":
            from mind2act_eval.tasks.CP04.mechanism import drawer_physics

            if not callable(drawer_physics.apply_rail_detent):
                raise ValueError("Missing rail detent")
        scene = sdk.build(spec, BuildContext(sim, runtime, ctx.assets, ctx.output_dir))
    if task == "CP01":
        ns = scene._ns

        def conveyor():
            d.joint("kt_drive").qpos[0] = 0.0
            d.actuator("kt_conveyor").ctrl[0] = ns["speedattr"].Get()[0]
            for i, op in enumerate(ns["reference_ops"]):
                d.mocap_pos[i] = op.Get()

        sim.before_physics = conveyor
    if task == "CP02":
        ns = scene._ns

        def motor():
            d.actuator("kt_motor").ctrl[0] = np.radians(ns["speed_attr"].Get())

        sim.before_physics = motor
        sim.dynamic_roots += (ns["cake_path"] + "/Demonstration",)
        if spec.difficulty == "hard":
            mirror(sim, ["/World/CP02V1/Cover"])
    if task == "CP03":
        ns = scene._ns
        mirror(sim, list(ns["bodies"]))
        sim.usd_motion += ("/World/DishLoading/Carriage",)

        def rack():
            actual = d.body("kt_carriage").xpos[0]
            d.actuator("kt_feed").ctrl[0] = (ns["carriage_op"].Get()[0] - actual) * 120
            if scene._selector:
                gear = scene._selector
                j = d.joint("kt_gear")
                target = np.radians(gear._drive.GetTargetPositionAttr().Get())
                m.joint("kt_gear").range[1] = np.radians(gear._joint.GetUpperLimitAttr().Get())
                d.qfrc_applied[m.joint("kt_gear").dofadr[0]] = np.clip(
                    3 * (target - j.qpos[0]) - 0.08 * j.qvel[0], -0.15, 0.15
                )

        sim.before_physics = rack
    if task == "CP04":
        jars = scene.native["jars"]

        rail = "/World/Cooking/MovingMiddleRails"
        sim.dynamic_roots += (rail,)
        xf = UsdGeom.Xformable(sim.stage.GetPrimAtPath(rail))
        op = xf.AddTranslateOp(opSuffix="mujocoRail")

        def move_rail():
            op.Set(Gf.Vec3d(0.0, float(d.joint("kt_drawer").qpos[0]) * 0.5, 0.0))

        sim.after_physics = move_rail

        def screws():
            for item in jars.items.values():
                lid = item["lid"].id
                mask = (m.eq_obj1id == lid) | (m.eq_obj2id == lid)
                d.eq_active[mask] = not item["released"]

        sim.before_physics = screws
    mj.mj_forward(m, d)
    return LiveScene(scene, runtime) if task == "CP04" else scene
