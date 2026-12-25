"""CP09 acquisition pads, moving board, ink and SDK-triggered mechanical latches."""

import re
import numpy as np
from mind2act_eval.contracts import BuildContext
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from .rigids import Runtime, LiveScene


class BoardRuntime(Runtime):
    def apply_task_collision_overlay(self, stage, descriptor):
        from mind2act_eval.robot.cp09_source_pads import define_physics_material
        from mind2act_eval.robot.task_collision_overlay import material_paths, validate_actual, expected_descriptor

        if descriptor != expected_descriptor() or self.spec.task_id != "CP09":
            raise ValueError("Unexpected CP09 pads")
        for side in ("Left", "Right"):
            path = material_paths(side)[0]
            if not stage.GetPrimAtPath(path):
                define_physics_material(stage, path)
        validate_actual(stage, descriptor)
        self.pads = descriptor["pads"]
        self.verify_task_collision_overlay(stage)

    def verify_task_collision_overlay(self, stage):
        for row in self.pads:
            parts = row["path"].split("/")
            g = self.sim.model.geom(parts[2][5:].lower() + "_" + parts[-2] + "_pad")
            if (
                stage != self.stage
                or not g.contype[0]
                or g.friction[0] != 2
                or not (np.allclose(g.pos, row["translate"]) and np.allclose(g.size * 2, row["scale"]))
            ):
                raise ValueError("CP09 MuJoCo pad changed")

    def receive(self, readings):
        if not self.receivers:
            return
        with self.imports():
            super().receive(readings)


def attachments(sim, roots):
    """Only activate an equality when the measured SDK event actually installs its joint."""
    stage = sim.stage
    model = sim.model
    d = sim.data
    queue = []
    for root, child in roots.items():
        if child == "board":
            events = {
                "StorageClip": "machine",
                "DeskClamp": "world",
                "LeftVerifiedFrameGrasp": "left_link6",
                "RightVerifiedFrameGrasp": "right_link6",
            }
        elif child.startswith("cap"):
            events = {
                "PullClosed": "pen" + child[3:],
                "VerifiedCapGrasp": "left_link6",
                "TrayDetent": "world",
                "PullGuide": child + "_guide",
            }
        elif child.startswith("pen"):
            events = {"VerifiedGraspLatch": "right_link6", "DockRetention": "world"}
        else:
            events = {"VerifiedGraspLatch": "left_link6"}
        for suffix, parent in events.items():
            queue.append((root + "/" + suffix, model.equality(child + "_to_" + parent).id))
    machine = UsdGeom.Xformable(stage.GetPrimAtPath("/World/CP09/StorageMachine")).GetOrderedXformOps()[0]

    def update():
        d.mocap_pos[model.body("machine").mocapid[0]] = machine.Get()
        for path, i in queue:
            joint = UsdPhysics.Joint(stage.GetPrimAtPath(path))
            if joint and path.endswith("/PullGuide") and not d.eq_active[i]:
                limits = UsdPhysics.LimitAPI(joint.GetPrim(), "transX")
                guide = model.body(model.eq_obj1id[i]).name
                model.joint(guide).range[:] = [limits.GetLowAttr().Get(), limits.GetHighAttr().Get()]
                d.joint(guide).qpos[0] = d.joint(guide).qvel[0] = 0.0
                model.eq_data[i, 3:10] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            enabled = bool(joint and joint.GetJointEnabledAttr().Get())
            if enabled and not d.eq_active[i] and not path.endswith("/PullGuide"):
                a, b = model.eq_obj1id[i], model.eq_obj2id[i]
                inv = Rotation.from_matrix(d.xmat[a].reshape(3, 3)).inv()
                model.eq_data[i, 3:6] = inv.apply(d.xpos[b] - d.xpos[a])
                model.eq_data[i, 6:10] = np.roll((inv * Rotation.from_matrix(d.xmat[b].reshape(3, 3))).as_quat(), 1)
            d.eq_active[i] = enabled

    return update


def restoration(spec, ctx):
    from mind2act_eval.tasks.CP09 import scene as sdk

    sim = ctx.sim
    roots = {}

    def resolve(path, name):
        match = re.fullmatch("CP09_(Marker|Cap)([0-9]+)", name)
        if match:
            body = ("pen" if match[1] == "Marker" else "cap") + match[2]
        else:
            body = {"CP09_Eraser": "eraser", "CP09_SupportedBoard": "board"}[name]
        roots[path] = body
        return sim.bind(path, body)

    def prepare():
        sim.bind("/World/CP09/StorageMachine", "machine")
        sim.usd_motion = ("/World/CP09/StorageMachine",)
        sim.dynamic_roots = ("/World/CP09/Shutter", *sim.usd_motion)
        sim.redraw = ("/World/CP09/Board/Visuals/ActualInk",)
        sim.set_colliders({"tray": "/World/CP09/ToolTray", "liner": "/World/CP09/ToolTray"})
        for path, name in roots.items():
            if name == "eraser" or name.startswith("pen"):
                sim.colliders[sim.model.geom(name + "_tip").id] = path + "/Contact"
        sim.colliders[sim.model.geom("paper").id] = "/World/CP09/Board/BoardContact"
        for i in range(sim.model.ngeom):
            g = sim.model.geom(i).name
            if g in ("Left", "Right"):
                sim.colliders[i] = f"/World/CP09/Board/Visuals/{g}HandleBridge"
            elif g.startswith("foot"):
                sim.colliders[i] = "/World/CP09/Board/Foot" + g[4:]
            elif g.startswith(("left_link", "right_link")):
                base = sim.colliders[i].rsplit("/", 1)[0]
                sim.colliders[i] = base + ("/CP09RubberPad" if g.endswith("_pad") else "/collisions/" + g)
        sim.before_physics = attachments(sim, roots)

    runtime = BoardRuntime(spec, ctx, resolve, prepare)
    sim.world = runtime
    with runtime.imports():
        scene = sdk.build(spec, BuildContext(sim, runtime, ctx.assets, ctx.output_dir))
    return LiveScene(scene, runtime)
