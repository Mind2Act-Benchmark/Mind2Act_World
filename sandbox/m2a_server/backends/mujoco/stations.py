"""SDK prop assembly and measurements for manipulation and memory stations."""

import hashlib
import numpy as np
from pxr import Usd, UsdGeom
import mujoco as mj
from mind2act_eval.robot import normalized_observation
from mind2act_eval.sim.source_assets import source_file

from .authoring import author
from .physics import anchor, Subscription


def arithmetic(spec, ctx):
    from mind2act_eval.tasks.E2 import scene as sdk

    case = sdk.validate(spec)
    sim = ctx.sim
    with author(sim.stage):
        from mind2act_eval.tasks.E2.mechanism.props import build_props

        props = build_props(sim.stage, ctx.output_dir / "private" / "E2", case, ctx.assets.resolve("font"))
    caps = [sim.bind(path + "/Cap", f"btn_key{i}") for i, path in enumerate(props["buttons"])]
    sim.dynamic_roots = (
        "/World/EKeyboard/Cover",
        str(props["registration"].GetPath()),
        str(props["sequence"].GetPath()),
    )
    for name in ("cover", "registration", "sequence"):
        sim.bind("/World/Proxies/" + name, "btn_" + name)
    sim.set_colliders()

    def cover():
        a = np.radians(props["lid_rotation"].Get()) / 2
        sim.data.mocap_quat[sim.model.body("btn_cover").mocapid[0]] = [np.cos(a), np.sin(a), 0.0, 0.0]

    sim.before_physics = cover
    cover()
    sim.settle(120)
    sim.contacts.clear()
    return sdk.ArithmeticScene(spec, ctx, case, props, caps)


def structure(spec, ctx):
    from mind2act_eval.tasks.CP08 import scene as sdk
    from mind2act_eval.tasks.CP08.instances import validate_assets
    from mind2act_eval.tasks.CP08.sensors import Contacts, Sensors, canonical_support_geometry
    from .scenes import joint_states

    row = validate_assets(spec, ctx.assets)
    source_file(ctx.assets, "station")
    textures = {k: ctx.assets.resolve(name) for k, name in (("plan.png", "cue_plan"), ("screen-idle.png", "cue_idle"))}
    for name, path in textures.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["cue_texture_sha256"][name]:
            raise ValueError("CP08 cue texture changed")
    sim = ctx.sim
    case = spec.config["source_case"]
    bodies = {}
    for block in case["blocks"] + case["distractors"]:
        k = block["id"]
        bodies[k] = sim.bind("/World/CP11/Blocks/" + k, k)
        bodies[k].set_world_pose(block["initial"], [1.0, 0.0, 0.0, 0.0])
    sim.set_colliders({"screen": "/World/CP11/GoalMonitor", "stacks_table": "/World/Worktable"})
    area = sim.stage.GetPrimAtPath("/World/CP11/BuildArea")
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
        .ComputeWorldBound(area)
        .ComputeAlignedRange()
    )
    limits = dict(lower=list(bounds.GetMin())[:2], upper=list(bounds.GetMax())[:2])
    screen = sim.stage.GetAttributeAtPath("/World/CP11Looks/Card_World_CP11_GoalMonitor_Screen/Texture.inputs:file")
    contacts = Contacts()

    def refresh(readings):
        contacts.rows.clear()
        for pair, points in readings.items():
            geometry = [dict(normal=n.tolist(), separation_m=d) for _, d, n, _ in points]
            contacts.rows[tuple(sorted(pair))] = dict(
                pair=sorted(pair),
                impulse_ns=np.sum([p[0] for p in points], axis=0).tolist(),
                contact_count=len(points),
                owned_support_points=canonical_support_geometry(pair, geometry),
            )

    sensors = Sensors(
        sim.stage,
        bodies,
        joint_states(sim),
        screen,
        textures,
        contacts,
        Subscription(sim, refresh),
        sim.arms("link6"),
        limits,
    )
    sensors.set_cue(True)
    sim.settle(120 + spec.config["source_projection"]["source_state_tick"])
    return sdk.StructureScene(spec, ctx, sensors)


def route(spec, ctx):
    from mind2act_eval.tasks.M1 import scene as sdk, mechanism
    from mind2act_eval.tasks.M1.environment import compile_environment
    from mind2act_eval.tasks.M1.validation_inputs import validate

    if spec.instance_id.startswith("VAL-M1-") or "clean_validation_authority" in spec.config:
        validate(spec, ctx.assets)
    sdk.require_baseline_clock(spec.clock)
    lay = sdk.layout()
    manifest = sdk.plain(spec.config["manifest"])
    desc = manifest["bodies"]
    frames, arrivals, _, _ = compile_environment(manifest, lay)
    sim = ctx.sim
    with author(sim.stage):
        mechanism.author_stage(sim.stage, manifest, lay)
    mechanism.runtime_collision(sim.stage, manifest)
    bodies = {}
    for k, d in desc.items():
        path = d["prim_path"]
        prefix, letter = path.rsplit("/", 1)[-1].split("_")
        bodies[k] = anchor(sim, path, prefix.lower() + "_" + letter)
    pads = {k: d["pad_prim"] for k, d in manifest["submission_stations"].items()}
    sim.set_colliders({"pad_" + k: p for k, p in pads.items()})
    covers = [k for k, s in desc.items() if s["kind"] == "cover"]
    target, cover = manifest["target_body_id"], manifest["target_cover_id"]

    def centers(k):
        return mechanism.body_center(*bodies[k].get_world_pose(), desc[k].get("center_offset_local", [0, 0, 0]))

    threshold = normalized_observation(lay["gripper_open_finger_m"])
    recorder = sdk.Recorder(
        {k: d["prim_path"] for k, d in desc.items()},
        centers,
        lambda: (bodies[target].get_linear_velocity(), bodies[target].get_angular_velocity()),
        sim.contacts,
        pads,
        covers,
        lambda: [sim.observe()[s + "_gripper"] > threshold for s in sim.q],
    )

    scripted = {}

    def position(body, pose):
        mocap = sim.model.body_mocapid[body.id]
        if mocap >= 0:
            sim.data.mocap_pos[mocap] = pose[:3]
            sim.data.mocap_quat[mocap] = pose[3:]
        else:
            joint = body._free()
            q = sim.model.jnt_qposadr[joint]
            v = sim.model.jnt_dofadr[joint]
            sim.data.qpos[q : q + 7] = pose
            sim.data.qvel[v : v + 6] = 0.0
            scripted[body] = pose

    for k, b in bodies.items():
        position(b, desc[k]["initial_pose_world"])
    if set(scripted) != {bodies[target], bodies[cover]}:
        raise ValueError("M1 release inventory mismatch")
    mj.mj_forward(sim.model, sim.data)

    def hold():
        for body, pose in scripted.items():
            position(body, pose)
        mj.mj_forward(sim.model, sim.data)

    sim.after_physics = hold

    class Writer(mechanism.EnvironmentWriter):
        def write(self, tick, phase, body, path, pose):
            if phase not in self.ALLOWED or path in self.locked:
                raise RuntimeError("Invalid M1 pose write")
            position(body, pose)
            self.log.append(dict(tick=tick, path=path, phase=phase))

    class Route(sdk.RouteScene):
        def before_step(self, tick):
            super().before_step(tick)
            if tick == self.physical_start:
                sim.after_physics = None
            mj.mj_forward(sim.model, sim.data)

    return Route(
        spec,
        ctx,
        dict(
            M=manifest,
            B=desc,
            lay=lay,
            frames=frames,
            arrivals=arrivals,
            writer=Writer(),
            bodies=bodies,
            stage=sim.stage,
            centers=centers,
            covers=covers,
            target=target,
            cover=cover,
            recorder=recorder,
            subscription=None,
        ),
    )


def conveyor(spec, ctx):
    from mind2act_eval.tasks.DR1 import scene as sdk, mechanism
    from mind2act_eval.tasks.DR1.evidence import ContactTable, Recorder

    sdk.validate_station_source(spec, ctx.assets)
    sim = ctx.sim
    lay = sdk.layout()
    with author(sim.stage):
        h = mechanism.author_scene(sim.stage, spec, lay)
    mechanism.snapshot_fixed(sim.stage, lay, h)
    items = spec.config["stream_goods"]
    bodies = [anchor(sim, path, item["identity"]) for item, path in zip(items, h.package_roots, strict=True)]
    sim.bind("/World/FR1/BeltContactSurface", "mo_belt")
    sim.set_colliders(
        {
            sim.model.geom(i).name: "/World/FR1/InspectionTray"
            for i in range(sim.model.ngeom)
            if sim.model.geom(i).name.startswith("mo_tray")
        }
    )
    sim.dynamic_roots = tuple(h.package_roots)
    speed = float(h.speed_attr.Get()[0])
    belt = sim.data.joint("mo_belt")

    def drive():
        belt.qpos[0] = 0.0
        sim.data.actuator("mo_belt").ctrl[0] = speed

    sim.before_physics = drive
    contacts = ContactTable(h.package_roots)
    activity = [False] * len(bodies)

    def refresh(readings):
        current = set()
        for pair, points in readings.items():
            current.add(tuple(sorted(pair)))
            sign = 1 if "/Goods_" in pair[0] else -1
            contacts.report(
                pair,
                True,
                float(np.linalg.norm(np.sum([p[0] for p in points], axis=0))),
                min(p[1] for p in points),
                max(sign * p[2][2] for p in points),
            )
        for pair in contacts.pairs.keys() - current:
            contacts.report(pair, False, 0.0, 1.0)

    for body, path in zip(bodies, h.package_roots, strict=True):
        body.set_world_pose(sim.initial[body.id, :3, 3])
        UsdGeom.Imageable(sim.stage.GetPrimAtPath(path)).MakeInvisible()
    sim.settle(lay["warmup_ticks"])
    for body in bodies:
        body.set_world_pose(sim.initial[body.id, :3, 3])
        body.set_linear_velocity(np.zeros(3))
        body.set_angular_velocity(np.zeros(3))
    recorder = Recorder(
        bodies, h.dims, contacts, activity, mechanism.parcel_extent, lambda: [float(belt.qvel[0]), 0.0, 0.0]
    )
    return sdk.ConveyorScene(
        spec,
        ctx,
        h,
        bodies,
        recorder,
        contacts,
        activity,
        Subscription(sim, refresh),
        spec.config["tray_bounds_m"],
        sim.stage,
    )
