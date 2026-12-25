"""CP10 launcher servos and physical shot activation."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import UsdGeom

from .physics import Subscription


class Launcher:
    def __init__(self, sim):
        self.sim = sim
        self.names = ["balls_x", "balls_yaw", "balls_pitch"]

    def get_joint_positions(self):
        return np.array([self.sim.data.joint(n).qpos[0] for n in self.names])

    def get_joint_velocities(self):
        return np.array([self.sim.data.joint(n).qvel[0] for n in self.names])

    def drive(self, x, yaw, pitch=0.0, initial=False):
        for key, target in zip(self.names, [x, np.radians(yaw), np.radians(pitch)], strict=True):
            self.sim.data.actuator(key).ctrl[0] = target
            if initial:
                self.sim.data.joint(key).qpos[0] = target


def arena(spec, ctx):
    from mind2act_eval.tasks.CP10 import scene as sdk

    sdk.require_physics_hz(spec)
    c = sdk.validate_binding(spec, ctx.assets)
    sim = ctx.sim
    m = sim.model
    root = sdk.ROOT
    launcher = Launcher(sim)
    names = list(c["objects"])
    bodies = {n: sim.bind(sdk.OBJECT_ROOT + n, "balls_" + n) for n in names}
    masks = {}
    for n in bodies:
        if n.startswith("ball"):
            g = m.geom("balls_" + n)
            masks[n] = int(g.contype[0]), int(g.conaffinity[0])
            g.contype[0] = g.conaffinity[0] = 0
            UsdGeom.Imageable(sim.stage.GetPrimAtPath(sdk.OBJECT_ROOT + n)).MakeInvisible()
    for name, path in [
        ("carriage", "Emitter/Carriage"),
        ("turret", "Emitter/Turntable"),
        ("launcher", "Emitter/Head"),
        ("countdown", "Countdown"),
        ("scoreboard", "Scoreboard"),
    ]:
        sim.bind(root + "/" + path, "balls_" + name)
    fixed = {}
    for i in range(m.ngeom):
        name = m.geom(i).name
        for side in ("near", "far"):
            if name.startswith("balls_" + side):
                fixed[name] = root + "/Nets/" + side.title()
    sim.set_colliders(fixed)
    sim.dynamic_roots = tuple(root + "/" + k for k in ("Countdown", "Scoreboard", "Cue")) + (sdk.OBJECT_ROOT + "ball",)
    sim.redraw = (root + "/Cue",)
    launcher.drive(c["arena"]["initial_slide_x_m"], c["arena"]["initial_yaw_deg"], initial=True)
    mj.mj_forward(m, sim.data)

    class Objects:
        def get_world_poses(self):
            return np.array([sim.data.xpos[b.id] for b in bodies.values()]), np.array(
                [sim.data.xquat[b.id] for b in bodies.values()]
            )

        def get_velocities(self):
            return np.array([np.roll(b.velocity(), 3) for b in bodies.values()])

    class Arena(sdk.ArenaScene):
        def before_step(self, tick):
            if tick != self.prefix.tick + 1:
                raise ValueError("CP10 clock mismatch")
            self.tick = tick
            h = self.machine.hardware
            launcher.drive(h["target_slide_x_m"], h["target_yaw_deg"], h["target_pitch_deg"])
            n = "ball" + str(h["shot_number"] - 1)
            if self.machine.status == "running" and h["release_now"] and n not in self.emitted:
                g = m.geom("balls_" + n)
                g.contype[0], g.conaffinity[0] = masks[n]
                m.body_gravcomp[bodies[n].id] = 0.0
                bodies[n].set_linear_velocity(c["objects"][n]["launch_velocity"])
                UsdGeom.Imageable(sim.stage.GetPrimAtPath(sdk.OBJECT_ROOT + n)).MakeVisible()
                self.emitted.add(n)

    instructions = json.loads((Path(sdk.__file__).parent / "config/instructions.json").read_text())
    instruction = next(row["en"] for row in instructions if spec.difficulty in row["d"])
    scene = Arena(spec, ctx, sim.stage, Objects(), launcher, names, dict(Slide=0, Yaw=1, Pitch=2), c, instruction)
    scene.source_physics_diagnostics = dict(engine="MuJoCo", timestep_s=m.opt.timestep)

    def refresh(readings):
        scene.active_contacts = {
            tuple(sorted(pair)): dict(active=True, physical=any(np.linalg.norm(p[0]) > 0 or p[1] <= 0 for p in points))
            for pair, points in readings.items()
        }

    scene.subscription = Subscription(sim, refresh)
    scene.prefix.observe(scene._measure(0))
    scene._update_public()
    return scene
