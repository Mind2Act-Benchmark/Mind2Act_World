"""Translate a 120 Hz SDK step into MuJoCo substeps and directed contact measurements."""

from collections import defaultdict

from mind2act_eval.robot import limited_target, normalized_observation, normalized_target
from mind2act_eval.sim.contacts import ContactLedger
import mujoco as mj
import numpy as np

SIDES = ("left", "right")


class Body:
    def __init__(self, sim, name):
        self.sim = sim
        self.id = sim.model.body(name).id
        self._rigid_prim_view = self

    def get_world_pose(self):
        d = self.sim.data
        return d.xpos[self.id].copy(), d.xquat[self.id].copy()

    def _free(self):
        index = self.sim.model.body_jntadr[self.id]
        if index < 0 or self.sim.model.jnt_type[index] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("Expected a free joint")
        return index

    def set_world_pose(self, position=None, orientation=None):
        sim = self.sim
        q = sim.model.jnt_qposadr[self._free()]
        if position is not None:
            sim.data.qpos[q : q + 3] = position
        if orientation is not None:
            sim.data.qpos[q + 3 : q + 7] = orientation
        mj.mj_forward(sim.model, sim.data)

    def set_linear_velocity(self, v):
        q = self.sim.model.jnt_dofadr[self._free()]
        self.sim.data.qvel[q : q + 3] = v

    def set_angular_velocity(self, v):
        q = self.sim.model.jnt_dofadr[self._free()]
        self.sim.data.qvel[q + 3 : q + 6] = self.sim.data.xmat[self.id].reshape(3, 3).T @ v

    def get_world_poses(self):
        return tuple(v[None] for v in self.get_world_pose())

    def velocity(self):
        v = np.empty(6)
        mj.mj_objectVelocity(self.sim.model, self.sim.data, mj.mjtObj.mjOBJ_XBODY, self.id, v, 0)
        return v

    def get_angular_velocity(self):
        return self.velocity()[:3]

    def get_linear_velocity(self):
        return self.velocity()[3:]

    def apply_forces_and_torques_at_pos(self, *, forces=None, positions=None, is_global, torques=None):
        if not is_global:
            raise ValueError("Expected a world space wrench")
        d = self.sim.data
        mj.mj_applyFT(
            self.sim.model,
            d,
            np.zeros(3) if forces is None else np.asarray(forces[0], float),
            np.zeros(3) if torques is None else np.asarray(torques[0], float),
            d.xipos[self.id] if positions is None else np.asarray(positions[0], float),
            self.id,
            d.qfrc_applied,
        )


class ContactView(ContactLedger):
    def __init__(self, sim):
        super().__init__()
        self.sim = sim

    def held_tilt(self, root):
        values = []
        for side in SIDES:
            if any(self.touch(root, other="/World/Robot" + side.title(), link=link) for link in ("link7", "link8")):
                rotation = self.sim.data.body(side + "_link6").xmat.reshape(3, 3)
                values.append(float(np.degrees(np.arccos(np.clip(-rotation[2, 0], -1.0, 1.0)))))
        return max(values, default=0.0)


class Simulation:
    def __init__(self, xml, spec, stage):
        if mj.__version__ != "4.2.0" or mj.mj_versionString() != "4.2.0":
            raise RuntimeError("MuJoCo 4.2.0 required")
        from .assembly import compile_episode

        m = self.model = compile_episode(xml, spec)
        d = self.data = mj.MjData(m)
        self.world = self
        self.stage = stage
        self.contacts = ContactView(self)
        self.dynamic_roots = ()
        self.usd_motion = ()
        self.additions = ()
        self.redraw = ()
        self.deform = {}
        self.before_physics = None
        self.after_physics = None
        self.slew = None
        self.min_opening = {}
        self.open_requested = set()
        self.on_contacts = None
        self.renderer = None
        self.wants_rgb = False
        self.steps = round(1 / (spec.clock.physics_hz * m.opt.timestep))
        if spec.clock.physics_hz != 120 or not np.isclose(120 * self.steps * m.opt.timestep, 1, rtol=1e-10, atol=0):
            raise ValueError("The model must integrate exactly one 120 Hz tick")
        self.paths = {}
        self.q, self.u = {}, {}
        rest = np.asarray(spec.config["robot_rest"], float)
        if rest.shape != (8,) or not np.isfinite(rest).all():
            raise ValueError("Invalid X5 initial pose")
        for side in SIDES:
            names = [f"{side}_link{i}" for i in range(1, 9)]
            self.q[side] = [m.joint(n).qposadr[0] for n in names]
            self.u[side] = [m.actuator(n).id for n in names]
            d.qpos[self.q[side]] = d.ctrl[self.u[side]] = rest
            for part in ["base_link", "camera_base", "camera", *(f"link{i}" for i in range(1, 9))]:
                self.paths[f"/World/Robot{side.title()}/Asset/{part}"] = side + "_" + part
        mj.mj_forward(m, d)
        self.initial = self.transforms()

    @property
    def current_time(self):
        return float(self.data.time)

    def transforms(self):
        d = self.data
        out = np.repeat(np.eye(4)[None], self.model.nbody, axis=0)
        out[:, :3, :3] = d.xmat.reshape(-1, 3, 3)
        out[:, :3, 3] = d.xpos
        return out

    def bind(self, path, name):
        self.paths[path] = name
        return Body(self, name)

    def arms(self, part):
        return {side.title(): Body(self, side + "_" + part) for side in SIDES}

    def prepare_observation(self, requires_rgb):
        self.wants_rgb = requires_rgb

    def observe(self):
        result = {}
        for side in SIDES:
            q = self.data.qpos[self.q[side]]
            result[side + "_arm"] = tuple(map(float, q[:6]))
            result[side + "_gripper"] = normalized_observation(float(q[6]))
        result["rgb"] = self.renderer.render() if self.wants_rgb else {}
        return result

    def apply(self, action):
        for side in SIDES:
            q7 = self.data.qpos[self.q[side][6]]
            grip = normalized_target(getattr(action, side + "_gripper"))[0]
            targets = (*getattr(action, side + "_arm"), *limited_target(grip, float(q7)))
            if not np.isfinite(targets).all():
                raise ValueError("Non-finite X5 target")
            if side in self.min_opening:
                floor = self.min_opening[side]
                if grip > max(floor):
                    self.open_requested.add(side)
                else:
                    self.open_requested.discard(side)
                fingers = [
                    max(limit, limited_target(grip, float(q))[0])
                    for q, limit in zip(self.data.qpos[self.q[side][6:]], floor, strict=True)
                ]
                targets = (*targets[:6], *fingers)
            if self.slew is not None:
                current = self.data.ctrl[self.u[side][:6]]
                targets = (*np.clip(targets[:6], current - self.slew, current + self.slew), *targets[6:])
            self.data.ctrl[self.u[side]] = targets

    def set_colliders(self, fixed=None, labels=None):
        """Map geometry to SDK collider paths before the first scored tick."""
        roots = {name: path for path, name in self.paths.items()}
        self.colliders = []
        for i, bid in enumerate(self.model.geom_bodyid):
            name = self.model.body(bid).name
            geom = self.model.geom(i).name or str(i)
            path = roots[name] if bid else (fixed or {}).get(geom, "/World/Worktable")
            local = i - self.model.body(bid).geomadr[0]
            label = labels(name, local) if labels else None
            self.colliders.append(f"{path}/{label or geom}")

    def set_fingertip_material(self, descriptor):
        """MuJoCo uses a single sliding coefficient and a margin/gap contact band."""
        if descriptor["task_id"] != "PR2":
            raise ValueError("Unexpected fingertip material")
        m = self.model
        ids = [m.geom(f"{side}_link{link}_0").id for side in SIDES for link in (7, 8)]
        if len(ids) != len(descriptor["colliders"]):
            raise ValueError("Incomplete PR2 fingertip coverage")
        margin = descriptor["contact_offset_m"]
        gap = margin - descriptor["rest_offset_m"]
        self.fingertips = (ids, descriptor["static_friction"], margin, gap)
        m.geom_friction[ids, 0] = descriptor["static_friction"]
        m.geom_margin[ids] = margin
        m.geom_gap[ids] = gap
        self.verify_task_collision_overlay(self.stage)

    def verify_task_collision_overlay(self, stage):
        ids, friction, margin, gap = self.fingertips
        m = self.model
        if not (
            stage is self.stage
            and np.all(m.geom_friction[ids, 0] == friction)
            and np.all(m.geom_margin[ids] == margin)
            and np.all(m.geom_gap[ids] == gap)
            and np.all(m.geom_contype[ids] != 0)
        ):
            raise ValueError("PR2 fingertip contact model changed")

    def settle(self, ticks, hold=None):
        """Keep only the final contact batch before the task establishes its reset anchor."""
        for i in range(ticks):
            if hold is not None:
                self.apply(hold)
            if i == ticks - 1:
                self.step()
            else:
                mj.mj_step(self.model, self.data, nstep=self.steps)

    def step(self, render=False):
        self.wants_rgb = False
        m, d = self.model, self.data
        if self.before_physics:
            self.before_physics()
        self.contacts.clear()
        readings = defaultdict(list)
        wrench = np.empty(6)
        for _ in range(self.steps):
            mj.mj_step(m, d)
            for i, c in enumerate(d.contact):
                if c.efc_address < 0:
                    continue
                if c.geom1 < 0 or c.geom2 < 0:
                    continue
                pair = self.colliders[c.geom1], self.colliders[c.geom2]
                mj.mj_contactForce(m, d, i, wrench)
                impulse = -(wrench[:3] @ c.frame.reshape(3, 3)) * m.opt.timestep
                readings[pair].append((impulse, float(c.dist), -c.frame[:3], c.pos.copy()))
        d.qfrc_applied.fill(0)
        mj.mj_forward(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError("MuJoCo integration failed")
        for pair, points in readings.items():
            impulses, distances, normals, _ = zip(*points, strict=True)
            self.contacts.record(
                *pair,
                active=True,
                impulse_ns=float(np.linalg.norm(np.sum(impulses, axis=0))),
                separation_m=min(distances),
                normals_on_collider0=normals,
            )
        if self.after_physics:
            self.after_physics()
        if self.on_contacts:
            self.on_contacts(readings)

    def close(self):
        if self.renderer:
            self.renderer.close()


class Joint:
    """Read a scalar joint in the SDK's coordinates."""

    def __init__(self, sim, name, offset=0.0, sign=1.0):
        self.joint = sim.data.joint(name)
        self.offset = np.array(offset, float).reshape(-1)
        self.sign = sign

    def get_joint_positions(self):
        return self.offset + self.sign * self.joint.qpos

    def get_joint_velocities(self):
        return self.sign * self.joint.qvel


def report_pairs(readings, previous, report):
    current = {tuple(sorted(pair)): points for pair, points in readings.items()}
    for pair in previous.keys() - current.keys():
        if previous[pair]["active"]:
            report(pair, False, 0.0, 1.0)
    for pair, points in current.items():
        report(pair, True, float(np.linalg.norm(np.sum([p[0] for p in points], axis=0))), min(p[1] for p in points))


class Subscription:
    """Lifetime of one measured contact callback."""

    def __init__(self, sim, callback):
        self.sim = sim
        self.callback = callback
        sim.on_contacts = callback

    def unsubscribe(self):
        if self.sim.on_contacts is self.callback:
            self.sim.on_contacts = None


def anchor(sim, root, name):
    """For authored props map USD world transforms to their initial body-local frame."""
    from pxr import UsdGeom

    body = sim.bind(root, name)
    matrix = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(sim.stage.GetPrimAtPath(root))).T
    matrix[:3, :3] /= np.linalg.norm(matrix[:3, :3], axis=0)
    sim.initial[body.id] = matrix
    return body
