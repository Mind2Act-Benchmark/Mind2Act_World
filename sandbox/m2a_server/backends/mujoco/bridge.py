"""Bind bridge-piece sensors and wheel velocity drives to the SDK's CP07 scene."""

from itertools import product

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from .physics import Body


def bridge(spec, ctx):
    from mind2act_eval.public_layouts import validate
    from mind2act_eval.tasks.CP07 import scene as sdk

    validate(spec)
    mode = spec.config.get("cp07_mode")
    if mode == "train_layout_test":
        from mind2act_eval.tasks.CP07.layout_identity import validate_identity

        validate_identity(spec)
    elif mode not in ("diagnostic_training", "source_bound_test", "independent_validation"):
        raise ValueError("Unsupported CP07 profile")
    config = sdk.load(spec, ctx.assets)
    sim = ctx.sim
    stage = sim.stage
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])

    def bounds(path, local=True):
        prim = stage.GetPrimAtPath(path)
        box = cache.ComputeUntransformedBound(prim) if local else cache.ComputeWorldBound(prim)
        aligned = box.ComputeAlignedRange()
        return np.array([aligned.GetMin(), aligned.GetMax()])

    def corners(limits):
        return np.array(list(product(*limits.T)))

    class VehicleSensors(sdk.NativeSensors):
        def __init__(self):
            self.np = np
            self.binding = config
            self.contacts = sim.contacts
            self.bodies = {}
            self.piece_corners = {}
            self.support_paths = {
                p for solution in config["solutions"] for slot in solution["slots"] for p in slot["support_paths"]
            }
            for piece in config["pieces"]:
                path = piece["path"]
                self.bodies[piece["id"]] = sim.bind(path, path.split("/")[-1])
                self.support_paths.add(path)
                self.piece_corners[piece["id"]] = corners(bounds(path))
            if any(not stage.GetPrimAtPath(p) for p in self.support_paths):
                raise ValueError("CP07 support geometry missing")
            self.car = sim.bind("/World/Car/Chassis", "Car")
            self.button = sim.bind("/World/StartButton", "StartButton")
            self.wheels = []
            for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Car")):
                if prim.IsA(UsdPhysics.RevoluteJoint):
                    name = prim.GetName()
                    sim.bind("/World/Car/" + name, name)
                    self.wheels.append(UsdPhysics.DriveAPI(prim, "angular"))
            if len(self.wheels) != 4:
                raise ValueError("CP07 wheel joint count mismatch")
            self.drive(False)
            self.hands = []
            for path, name in sim.paths.items():
                if path.startswith("/World/Robot") and path.split("/")[-1] in (
                    "link6",
                    "link7",
                    "link8",
                    "camera_base",
                    "camera",
                ):
                    self.hands.append((Body(sim, name), corners(bounds(path))))
            chassis = bounds("/World/Car/Chassis")
            self.car_local_center = chassis.mean(axis=0)
            self.car_local_corners = corners(chassis)
            self.bank_lower, self.bank_upper = bounds("/World/Terrain/BankRight", False)[:, :2]
            self.support_z = float(bounds("/World/Worktable", False)[1, 2])
            terrain = [
                p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Terrain")) if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            fixed = {"wc_g0": "/World/Worktable"}
            for i, prim in enumerate(terrain, 1):
                name = f"wc_g{i}"
                geom = sim.model.geom(name)
                mesh_id = geom.dataid[0]
                if mesh_id < 0:
                    raise ValueError("Expected a terrain mesh")
                start = sim.model.mesh_vertadr[mesh_id]
                local = sim.model.mesh_vert[start : start + sim.model.mesh_vertnum[mesh_id]]
                world = local @ sim.data.geom_xmat[geom.id].reshape(3, 3).T + sim.data.geom_xpos[geom.id]
                extents = np.array([world.min(axis=0), world.max(axis=0)])
                if not np.allclose(extents, bounds(str(prim.GetPath()), False), atol=1e-5):
                    raise ValueError("CP07 collider alignment mismatch: " + name)
                fixed[name] = str(prim.GetPath())
            sim.set_colliders(fixed)
            sim.settle(180)
            self.contacts.clear()
            self.button_rest = float(self.button.get_world_pose()[0][2])

        def drive(self, on, correction=0.0):
            super().drive(on, correction)
            for drive in self.wheels:
                target = drive.GetTargetVelocityAttr().Get()
                sim.data.actuator("drive_" + drive.GetPrim().GetName()).ctrl[0] = np.deg2rad(target)

    return sdk.BridgeScene(spec, ctx, config, VehicleSensors())
