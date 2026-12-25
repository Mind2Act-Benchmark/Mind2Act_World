"""Scoped SDK authoring imports for stations with procedural props.

Each Harbor process owns one simulation. Imports exist only while the SDK builds
the scene or updates task-owned state. Dynamics and measured contact data always come from that simulation.
"""

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import mujoco as mj
import numpy as np
import pxr
from pxr import UsdGeom

from .authoring import author
from .physics import Body, Subscription


class Batch:
    def __init__(self, bodies):
        self.prim_paths = list(bodies)
        self.bodies = list(bodies.values())
        self.count = len(self.bodies)

    def initialize(self):
        if not self.bodies:
            raise ValueError("Empty rigid view")

    def get_world_poses(self):
        return tuple(np.array(a) for a in zip(*(body.get_world_pose() for body in self.bodies), strict=True))

    def get_transforms(self):
        p, q = self.get_world_poses()
        return np.c_[p, np.roll(q, -1, axis=1)]

    def get_linear_velocities(self):
        return np.array([body.get_linear_velocity() for body in self.bodies])

    def get_angular_velocities(self):
        return np.array([body.get_angular_velocity() for body in self.bodies])

    def get_velocities(self):
        return np.c_[self.get_linear_velocities(), self.get_angular_velocities()]

    def apply_forces_and_torques_at_pos(self, *, forces, positions, torques, is_global):
        for i, b in enumerate(self.bodies):
            b.apply_forces_and_torques_at_pos(
                forces=forces[i : i + 1],
                positions=positions[i : i + 1],
                torques=torques[i : i + 1],
                is_global=is_global,
            )


class ForceView:
    def __init__(self, runtime, prim_paths_expr, filter_paths_expr, **kwargs):
        self.runtime = runtime
        self.root = prim_paths_expr
        self.other = filter_paths_expr[0]

    def initialize(self):
        if not all(self.runtime.stage.GetPrimAtPath(p) for p in (self.root, self.other)):
            raise ValueError("Missing cover contact body")

    def net(self, dt, other=""):
        result = np.zeros(3)
        for pair, points in self.runtime.readings.items():
            for a, b, sign in ((*pair, 1.0), (*pair[::-1], -1.0)):
                if a.startswith(self.root + "/") and b.startswith(other):
                    result += sign * np.sum([p[0] for p in points], axis=0)
        return result / dt

    def get_net_contact_forces(self, dt):
        return self.net(dt)[None]

    def get_contact_force_matrix(self, dt):
        return self.net(dt, self.other)[None, None]


class Runtime:
    def __init__(self, spec, ctx, resolve, prepare):
        self.sim = ctx.sim
        self.stage = self.sim.stage
        self.spec = spec
        self.resolve = resolve
        self.prepare = prepare
        self.scene = self
        self.rest = np.array(spec.config["robot_rest"], float)
        self.log_settings = {}
        self.receivers = []
        self.previous = set()
        self.readings = {}
        self.initialized = False
        self.sim.on_contacts = self.receive

    def add(self, view):
        return view

    def single(self, prim_path, name=None, **kwargs):
        if prim_path in self.sim.paths:
            return Body(self.sim, self.sim.paths[prim_path])
        return self.resolve(prim_path, name)

    def batch(self, prim_paths_expr, name=None, **kwargs):
        paths = [prim_paths_expr] if isinstance(prim_paths_expr, str) else prim_paths_expr
        return Batch({p: self.single(p, name) for p in paths})

    def subscribe_contact_report_events(self, callback):
        self.receivers.append(callback)
        return Subscription(self.sim, self.receive)

    def receive(self, readings):
        self.readings = readings
        if not self.receivers:
            return
        headers, data = [], []
        ids = {path: i for i, path in enumerate(self.sim.colliders)}
        for pair in sorted(readings.keys() | self.previous):
            points = readings.get(pair, ())
            headers.append(
                SimpleNamespace(
                    collider0=ids[pair[0]],
                    collider1=ids[pair[1]],
                    type=0 if not points else 1 if pair not in self.previous else 2,
                    contact_data_offset=len(data),
                    num_contact_data=len(points),
                )
            )
            data.extend(SimpleNamespace(impulse=i, normal=n, separation=d, position=p) for i, d, n, p in points)
        self.previous = set(readings)
        for receiver in self.receivers:
            receiver(headers, data)

    def configure_arm_reference_slew(self, rate):
        self.sim.slew = rate / self.spec.clock.physics_hz
        return dict(
            physics_hz=self.spec.clock.physics_hz,
            arm_reference_slew_rad_s=rate,
            per_physics_tick_delta_limit_rad=self.sim.slew,
            native_parameter=False,
        )

    def articulations(self, world):
        from .scenes import joint_states

        return joint_states(self.sim)

    def prepare_stage(self, stage):
        if stage != self.stage:
            raise ValueError("Changed USD station")
        return dict(configuration=dict(profile_id="MuJoCo-4.2.0-X5", rest=self.rest.tolist()))

    def attach_cameras(self, stage):
        from ..isaac import DEFAULT_CAMERA_PATHS

        if not all(UsdGeom.Camera(stage.GetPrimAtPath(p)) for p in DEFAULT_CAMERA_PATHS.values()):
            raise ValueError("Missing X5 camera")

    def mount_bases(self, stage, rows, **kwargs):
        """The MJCF station already has fixed bases. Verify the requested mount transforms."""
        from scipy.spatial.transform import Rotation

        if stage != self.stage or len(rows) != 2 or {r["name"].lower() for r in rows} != self.sim.q.keys():
            raise ValueError("Expected both X5 bases")
        for row in rows:
            base = self.sim.data.body(row["name"].lower() + "_base_link")
            rotation = Rotation.from_euler("xyz", row["euler_deg"], degrees=True).as_matrix()
            if not (
                np.allclose(base.xpos, row["position"], atol=1e-6, rtol=0)
                and np.allclose(base.xmat.reshape(3, 3), rotation, atol=1e-6, rtol=0)
            ):
                raise ValueError("MJCF base pose differs from station")

    def verify(self, robots, stage):
        report = self.prepare_stage(stage)
        report["measured"] = {k: r.get_joint_positions().tolist() for k, r in robots.items()}
        if len(robots) != 2 or not all(np.allclose(q, self.rest, atol=1e-4) for q in report["measured"].values()):
            raise ValueError("X5 reset mismatch")
        return report

    def rest_pose(self):
        return self.rest.copy()

    def reset_to_rest(self):
        d = self.sim.data
        for side, indices in self.sim.q.items():
            d.qpos[indices] = d.ctrl[self.sim.u[side]] = self.rest
            for i in range(1, 9):
                d.joint(f"{side}_link{i}").qvel[0] = 0
        mj.mj_forward(self.sim.model, d)

    def park_arm(self, side, delta):
        side = side.lower()
        q = self.rest[:6] + delta
        self.sim.data.qpos[self.sim.q[side][:6]] = self.sim.data.ctrl[self.sim.u[side][:6]] = q
        mj.mj_forward(self.sim.model, self.sim.data)

    def reset(self):
        if not self.initialized:
            self.prepare()
            self.initialized = True
        self.reset_to_rest()

    def initialize(self, world):
        self.reset()

    def get_physics_context(self):
        return self

    def set_solver_type(self, solver):
        self.log_settings["requested_source_solver"] = solver

    def render(self):
        if self.sim.renderer and self.sim.wants_rgb:
            return self.sim.renderer.render()
        return None

    def observe(self):
        return self.sim.observe()

    def apply(self, action):
        self.sim.apply(action)

    def step(self, render=False):
        self.sim.step(render)

    @contextmanager
    def imports(self):
        modules = {}

        def module(path, **attrs):
            if path not in modules:
                modules[path] = ModuleType(path)
                if "." in path:
                    parent, key = path.rsplit(".", 1)
                    setattr(module(parent), key, modules[path])
            vars(modules[path]).update(attrs)
            return modules[path]

        module("isaacsim.core.prims", SingleRigidPrim=self.single, RigidPrim=self.batch)
        module(
            "isaacsim.core.utils.prims",
            is_prim_non_root_articulation_link=lambda prim_path: not prim_path.endswith("/base_link"),
        )
        module("isaacsim.core.api.sensors.rigid_contact_view", RigidContactView=lambda **kw: ForceView(self, **kw))
        module("omni.usd", get_context=lambda: SimpleNamespace(get_stage=lambda: self.stage))
        module("omni.physx", get_physx_simulation_interface=lambda: self)
        module(
            "omni.physx.bindings._physx",
            ContactEventType=SimpleNamespace(CONTACT_LOST=0, CONTACT_FOUND=1, CONTACT_PERSISTS=2),
        )
        module(
            "carb.settings",
            get_settings=lambda: SimpleNamespace(get=self.log_settings.get, set=self.log_settings.__setitem__),
        )
        if modules.keys() & sys.modules.keys() or hasattr(pxr, "PhysicsSchemaTools"):
            raise RuntimeError("Requires an isolated OpenUSD worker")
        with author(self.stage):
            sys.modules.update(modules)
            pxr.PhysicsSchemaTools = SimpleNamespace(intToSdfPath=lambda index: self.sim.colliders[index])
            try:
                yield
            finally:
                del pxr.PhysicsSchemaTools
                for name in modules:
                    sys.modules.pop(name, None)

    @property
    def current_time(self):
        return self.sim.current_time

    def gripper_open_requested(self, side):
        return side in self.sim.open_requested

    def set_gripper_min_opening(self, side, values):
        self.sim.open_requested.discard(side)
        if values is None:
            self.sim.min_opening.pop(side, None)
        else:
            self.sim.min_opening[side] = np.asarray(values).copy()


class LiveScene:
    """Supply the SDK's display and joint authoring dependencies while its hooks execute."""

    def __init__(self, scene, runtime):
        self.source = scene
        self.runtime = runtime

    def __getattr__(self, name):
        return getattr(self.source, name)

    def before_step(self, tick):
        with self.runtime.imports():
            self.source.before_step(tick)

    def after_step(self, tick):
        with self.runtime.imports():
            self.source.after_step(tick)
