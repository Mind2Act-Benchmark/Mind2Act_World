"""Build the dataset's task classes with measured MuJoCo poses and contact reports."""

from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from .bridge import bridge
from .arena import arena
from .board import restoration
from .kitchen import kitchen
from . import precision, controls, stations, motion


def bakery(spec, ctx):
    import trimesh
    from mind2act_eval.tasks.P1 import scene as sdk
    from mind2act_eval.tasks.P1.validation_inputs import validate

    if spec.instance_id.startswith("VAL-P1-") or "clean_validation_authority" in spec.config:
        validate(spec, ctx.assets)
    sdk.require_physics_hz(spec)
    sim = ctx.sim
    manifest = sdk._load_json(ctx, "manifest")
    cards = Path(ctx.assets.resolve("cards"))
    required = (*sdk.REQUIRED_CARDS, *(f"hard_order{i}.png" for i in range(len(manifest["case"]["orders"]))))
    for card in required:
        if not (cards / card).is_file():
            raise FileNotFoundError(card)
    bodies, offsets, meshes, hulls = {}, {}, {}, {}
    with np.load(ctx.assets.resolve("geometry"), allow_pickle=False) as source:
        for item in manifest["foods"]:
            name = item["id"]
            body = bodies[name] = sim.bind(item["prim_path"], name)
            pos, quat = body.get_world_pose()
            offsets[name] = Rotation.from_quat(np.roll(quat, -1)).inv().apply(item["center"] - pos)
            hulls[name] = source["food_" + name]
        for item in manifest["containers"]:
            name = item["id"]
            key = "cup_" + name
            sim.bind(item["prim_path"], key)
            meshes[name] = trimesh.Trimesh(
                vertices=source[key + "_vertices"], faces=source[key + "_faces"], process=False
            )
    sim.set_colliders()
    scene = sdk.PScene(
        spec,
        ctx,
        sim.stage,
        manifest,
        bodies,
        offsets,
        meshes,
        hulls,
        cards,
        sim.stage.GetAttributeAtPath(manifest["screen_texture_attr"]),
        sdk.OrderClock(manifest["case"]["orders"]),
    )
    scene.set_screen("hard_idle.png")

    def refresh(_readings):
        scene.contact_pairs.clear()
        for pair, (active, impulse, _) in sim.contacts.pairs.items():
            scene.contact_pairs[pair] = dict(active=active, max_impulse_Ns=impulse)

    sim.on_contacts = refresh
    return scene


def tray(spec, ctx):
    from mind2act_eval.tasks.DR4 import scene as sdk
    from mind2act_eval.tasks.DR4.mechanism.contacts import ContactReadings
    from mind2act_eval.tasks.DR4.mechanism.seeded import apply

    sdk.validate(spec)
    sim = ctx.sim
    seeded = apply(sim.stage, spec)
    shell = np.asarray(UsdGeom.Mesh(sim.stage.GetPrimAtPath("/World/PR7/Tray/Shell")).GetPointsAttr().Get())
    if shell.shape != (240, 3):
        raise ValueError("Invalid DR4 tray shell")
    x, y = spec.config["task_condition"]["goal_offset_xy_m"]
    geometry = dict(
        polygon=shell[96:144, :2].tolist(),
        floor_z=float(shell[192, 2]),
        rim_z=float(shell[144, 2]),
        goal=[x, 0.15 + y, spec.config["source_support_z_m"] + 0.016],
    )
    bodies = {"tray": sim.bind("/World/PR7/Tray", "balls_tray")}
    for i in range(spec.config["source_case"]["ball_count"]):
        bodies[f"Ball{i}"] = sim.bind(f"/World/PR7/Ball{i}", f"balls_Ball{i}")
    fixed = {"balls_DestinationPlatform": "/World/PR7/GoalPlatform"}
    for i in range(sim.model.ngeom):
        name = sim.model.geom(i).name
        if name.startswith("balls_Column") or name == "balls_StartPlatform":
            fixed[name] = "/World/PR7/" + name.removeprefix("balls_")
    sim.set_colliders(fixed)
    sim.settle(240)
    contacts = ContactReadings()

    def refresh(readings):
        contacts.support_normals.clear()
        for pair, points in readings.items():
            sign = 1 if pair[0].startswith("/World/PR7/Tray/") else -1
            contacts.record(pair, [p[0] for p in points], max(sign * p[2][2] for p in points))

    sim.on_contacts = refresh
    return sdk.TrayScene(spec, ctx, bodies, sim.arms("link6"), contacts, None, geometry, seeded)


def balance(spec, ctx):
    from mind2act_eval.tasks.CP06 import scene as sdk
    from mind2act_eval.tasks.CP06.controls import BalanceControls
    from mind2act_eval.tasks.CP06.rider_latch import RiderLatch
    from mind2act_eval.tasks.CP06.sensors import BALANCE, Sensors

    sdk.validate_assets(spec, ctx.assets)
    sim = ctx.sim
    paths = [o["path"] for o in spec.config["source_task"]["all_objects"]]
    paths.extend(BALANCE + "/" + part for part in ("Base", "Beam", "PanLeft", "PanRight"))
    if spec.difficulty != "easy":
        paths.append("/World/Task/CalibrationButton")
    if spec.difficulty == "hard":
        paths.append(BALANCE + "/Rider")
    bodies = {p: sim.bind(p, p.removesuffix("/Body").split("/")[-1]) for p in paths}

    def label(name, i):
        if name in ("PanLeft", "PanRight") and i >= 2:
            return f"RimCollider{i - 2}"
        if name == "Rider" and i == 3:
            return "Grip"
        return None

    sim.set_colliders(labels=label)
    controls = latch = None
    if spec.difficulty != "easy":
        controls = BalanceControls(
            sim.stage, bodies["/World/Task/CalibrationButton"], bodies[BALANCE + "/Base"], bodies[BALANCE + "/Beam"]
        )
    if spec.difficulty == "hard":
        joint = sim.model.joint("rider")
        sim.model.jnt_stiffness[joint.id] = 0
        sim.model.dof_damping[joint.dofadr[0]] = 0
        latch = RiderLatch(bodies[BALANCE + "/Beam"], bodies[BALANCE + "/Rider"])
    sensors = Sensors(
        ctx, sdk.to_json(spec.config["source_task"]), bodies, sim.arms("base_link"), sim.arms("link6"), controls, latch
    )
    table = sim.stage.GetPrimAtPath("/World/Worktable")
    if table:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        sensors.support_z = float(cache.ComputeWorldBound(table).ComputeAlignedRange().GetMax()[2])
    return sdk.BalanceScene(spec, ctx, sensors)


def memory(spec, ctx):
    from mind2act_eval.tasks.M2 import scene as sdk
    from mind2act_eval.tasks.M2.native_stage import check_stage
    from pxr import UsdPhysics

    class CardSensors(sdk.NativeSensors):
        def __init__(self, sim, binding):
            stage = sim.stage
            self.rest = list(binding["button_rest_m"])
            count = len(binding["card_identities"])
            self.structure = check_stage(stage, count)
            self.buttons, self.cards, self.drives, self.paired, self.hinge_frames = [], [], [], [], []
            self.contacts = sim.contacts
            self.motors = []
            for i in range(count):
                root = "/World/Memory/"
                self.buttons.append(sim.bind(root + f"Buttons/Key{i}", f"btn_key{i}"))
                self.cards.append(sim.bind(root + f"Cards/Card{i}", f"btn_card{i}"))
                joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(root + f"Joints/Card{i}"))
                self.hinge_frames.append(
                    tuple(
                        [float(q.GetReal()), *map(float, q.GetImaginary())]
                        for q in (joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get())
                    )
                )
                drive = UsdPhysics.DriveAPI(joint.GetPrim(), "angular")
                self.drives.append(drive)
                self.paired.append(UsdGeom.Imageable(stage.GetPrimAtPath(root + f"Paired{i}")))
                motor = sim.data.actuator(f"btn_card{i}")
                motor.ctrl[0] = np.deg2rad(drive.GetTargetPositionAttr().Get())
                self.motors.append(motor)
            sim.set_colliders()
            sim.settle(240)
            self.contacts.clear()

        def set_card_targets(self, desired, matched):
            super().set_card_targets(desired, matched)
            for motor, target in zip(self.motors, desired, strict=True):
                motor.ctrl[0] = np.deg2rad(target)

    if spec.config.get("m2_mode") not in (
        "diagnostic_training",
        "source_bound_test",
        "source_bound_validation",
        "source_bound_mini",
    ):
        raise ValueError("Unsupported M2 profile")
    binding = sdk.load(spec, ctx.assets)
    return sdk.MemoryScene(spec, ctx, binding, CardSensors(ctx.sim, binding))


class ArmState:
    dof_names = ["joint" + str(i) for i in range(1, 9)]

    def __init__(self, sim, side):
        self.data = sim.data
        self.q = sim.q[side]
        self.v = [sim.model.joint(f"{side}_link{i}").dofadr[0] for i in range(1, 9)]

    def get_joint_positions(self):
        return self.data.qpos[self.q]

    def get_joint_velocities(self):
        return self.data.qvel[self.v]


def joint_states(sim):
    return {side.title(): ArmState(sim, side) for side in sim.q}


def task_contacts(readings):
    result = {}
    for ordered, points in readings.items():
        if not any(p.startswith("/World/Task/") for p in ordered):
            continue
        pair = tuple(sorted(ordered))
        sign = 1 if pair == ordered else -1
        result[pair] = [
            dict(
                position=pos.tolist(),
                normal=(sign * normal).tolist(),
                separation=distance,
                impulse=(sign * impulse).tolist(),
            )
            for impulse, distance, normal, pos in points
        ]
    return result


def stacking(spec, ctx):
    from mind2act_eval.tasks.P2 import scene as sdk

    source, geometry = sdk.validate(spec, ctx)
    sim = ctx.sim
    sdk.author_task(sim.stage, source, geometry, ctx.assets)
    names = [*geometry["target_initial_xyz"], "Lid", *geometry["decoy_xyz"]]
    bodies = {n: sim.bind("/World/Task/" + n, n) for n in names}
    fixed = {}
    for i in range(sim.model.body(0).geomnum[0]):
        name = sim.model.geom(i).name
        if name.startswith("wc_g"):
            fixed[name] = "/World/Task/Board" if name == "wc_g0" else "/World/Task/Stove"
    sim.set_colliders(fixed)
    rest = tuple(spec.config["robot_rest"][:6])
    action = sdk.Action(rest, rest, 1.0, 1.0)
    contacts = sdk.Manifolds()

    def refresh(readings):
        contacts.pairs = task_contacts(readings)

    sim.on_contacts = refresh
    sim.settle(960, action)
    return sdk.MeasurementScene(spec, ctx, source, geometry, bodies, joint_states(sim), contacts)


def navigation(spec, ctx):
    from mind2act_eval.tasks.S2 import scene as sdk

    class Navigation(sdk.NavigationScene):
        def before_step(self, tick):
            super().before_step(tick)
            self.ctx.sim.data.ctrl[motors] = self.target

    source, config = sdk.validate(spec, ctx.assets)
    sim = ctx.sim
    slider = sim.bind(sdk.SLIDER, "slider")
    buttons = {n: sim.bind(sdk.CONTROLS + n + "/Cap", n) for n in config["direction_control"]["buttons"]}
    for i in range(1, sim.model.nbody):
        name = sim.model.body(i).name
        if name.startswith(("Left", "Right")):
            sim.bind("/World/Task/Design/" + name, name)
    sim.set_colliders({f"rim_{n}": sdk.BOARD_RIM_PREFIX + n for n in ("left", "right", "bottom", "top")})
    sim.colliders[sim.model.geom("floor").id] = "/World/Task/Board/floor"
    motors = []
    for axis in ("j0", "j1"):
        joint = sim.model.joint(axis)
        (idx,) = np.flatnonzero(sim.model.actuator_trnid[:, 0] == joint.id)
        motors.append(idx)
    contacts = sdk.Manifolds()

    def refresh(readings):
        points = task_contacts(readings)
        for pair in sorted(set(points) | set(contacts.points)):
            rows = points.get(pair, [])
            contacts.events.append(
                dict(
                    pair=list(pair),
                    active=bool(rows),
                    contact_count=len(rows),
                    min_separation_m=min((p["separation"] for p in rows), default=1.0),
                    points=rows,
                )
            )
        contacts.points = points
        contacts.active = dict.fromkeys(points, True)

    sim.on_contacts = refresh
    return Navigation(spec, ctx, source, config, slider, buttons, joint_states(sim), contacts)


def instrument(spec, ctx):
    from mind2act_eval.sim.source_assets import source_file

    linear = spec.task_id == "PR1"
    if linear:
        from mind2act_eval.tasks.PR1 import scene as sdk, mechanism
    else:
        from mind2act_eval.tasks.PR2 import scene as sdk, mechanism
        from mind2act_eval.robot.pr2_source_contacts import expected_descriptor

    sdk.validate(spec)
    source_file(ctx.assets, "station")
    sim = ctx.sim
    cfg = spec.config
    layout = sdk._config("layout.json")
    levels = sdk._config("levels.json")
    z = layout["support_z_m"]
    shift = (0.0, layout["base_shift_y_m"] + cfg["fixture_y_offset_m"], 0.0)
    textures = ctx.output_dir / spec.task_id
    font = sdk.font_loader(ctx.assets, spec)
    if linear:
        model = sdk.ResistanceModel.from_config(levels)
        scale = textures / "ruler_ohm.png"
        mechanism.write_scale_texture(scale, font)
        mechanism.author_geometry(sim.stage, z, model.position_m(cfg["initial_ohm"]), scale.resolve(), shift)
        colliders = mechanism.apply_physics(sim.stage, z, shift, layout["physics"])
        path = mechanism.CARRIAGE
        body = sim.bind(path, "instruments_Carriage")

        def read():
            return tuple(body.get_world_pose()[0])

        def value():
            return model.ohm(read()[0])

        unit, tolerance, scene = "ohm", "tolerance_ohm", sdk.RheostatScene
    else:
        model = sdk.VoltageModel.from_config(layout["value_mapping"])
        mechanism.write_textures(textures, font)
        geometry = mechanism.author_geometry(
            sim.stage, z, model.yaw_deg(cfg["initial_volt"]), textures.resolve(), shift, layout["knob_diameter_mm"]
        )
        colliders = mechanism.apply_physics(
            sim.stage, geometry["dial_cy"], geometry["deck"], shift, layout["physics"], layout["joint_limit_deg"]
        )
        sim.set_fingertip_material(expected_descriptor(spec))
        path = mechanism.KNOB
        body = sim.bind(path, "instruments_VoltageKnob")

        def read():
            return sdk.yaw_deg(sim.data.xmat[body.id].reshape(3, 3)[:2, :2])

        def value():
            return model.volts(read())

        unit, tolerance, scene = "volt", "tolerance_V", sdk.VoltageScene
    sim.set_colliders()
    if abs(value() - cfg["initial_" + unit]) > levels["levels"][spec.difficulty][tolerance]:
        raise ValueError("Instrument initial reading mismatch")
    target = cfg["target_" + unit]
    recorder = sdk.Recorder(
        value,
        lambda: sim.contacts.touch(path, robot_only=True),
        spec.task_id,
        spec.instance_id,
        target,
        spec.clock.physics_hz,
        sdk.window_ticks(spec.clock.physics_hz, sdk.HOLD_SECONDS),
    )
    instruction = layout["instruction"].replace("{TARGET}", f"{target:g}")
    return scene(spec, ctx, recorder, instruction, colliders, read, model)


def restore_slide_frame(sim, body, joint):
    """Reconstruct the USD joint origin without moving an already settled key.

    The converted key transform includes its initial travel under gravity. A
    spring referenced to that pose applies the weight deflection a second time.
    """
    from pxr import UsdPhysics

    slide = UsdPhysics.PrismaticJoint(joint)
    if not slide or slide.GetBody0Rel().GetTargets() or slide.GetAxisAttr().Get() != "Z":
        raise ValueError("Expected a world-anchored vertical key joint")
    anchor = np.array(slide.GetLocalPos0Attr().Get()) - np.array(slide.GetLocalPos1Attr().Get())
    model = sim.model
    jid = model.body_jntadr[body.id]
    delta = model.body_pos[body.id, 2] - anchor[2]
    model.body_pos[body.id, 2] = anchor[2]
    sim.data.qpos[model.jnt_qposadr[jid]] += delta


def keyboard(spec, ctx):
    from types import SimpleNamespace
    from mind2act_eval.tasks.CP05 import scene as sdk
    from mind2act_eval.tasks.CP05.mechanism.rack import RackGeometry
    from pxr import UsdShade

    sdk.validate_assets(spec, ctx.assets)
    sim = ctx.sim
    stage = sim.stage
    sides = ("Left",) if spec.difficulty == "easy" else ("Left", "Right")
    root = "/World/CP12/"
    tools = {
        s: sim.bind(f"{root}Tools/{s}/Mallet", "instruments_Mallet" + (s if len(sides) > 1 else "")) for s in sides
    }
    button = sim.bind(root + "StartFace", "instruments_StartFace")
    volume = sim.bind(root + "VolumeCap", "instruments_VolumeCap")
    keys = {}
    for color, count in (("White", 29), ("Black", 20)):
        for i in range(count):
            name = f"{color}{i:02d}"
            body = sim.bind(f"{root}Keyboard/Keys/{name}", "instruments_" + name)
            restore_slide_frame(sim, body, stage.GetPrimAtPath(root + "Keyboard/Joints/" + name))
            if color == "White":
                keys[i] = body
    fixed = {}
    for side in sides:
        for part in ("RackBase", "Cradle0", "Cradle1"):
            fixed[f"instruments_Tools_{side}_{part}"] = f"{root}Tools/{side}"

    def label(name, i):
        if name.startswith("instruments_Mallet") and i == 1:
            return "SoftTip"
        return None

    sim.set_colliders(fixed, label)
    rack = RackGeometry(stage, sides)
    table = stage.GetPrimAtPath("/World/Worktable")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    support = {
        s: cache.ComputeWorldBound(table).ComputeAlignedRange().GetMax()[2] if table else rack.bounds[s][1][2]
        for s in sides
    }
    positions = {"StartFace": button.get_world_pose()[0], "VolumeCap": volume.get_world_pose()[0]}
    policy = sdk.KeyPressPolicy(keys)
    ticks = 0
    while not policy.ready:
        sim.step()
        ticks += 1
        policy.observe_idle(
            {i: 0.822 - float(body.get_world_pose()[0][2]) for i, body in keys.items()},
            clear=not any(sim.contacts.touch(f"{root}Keyboard/Keys/White{i:02d}", robot_only=True) for i in keys),
        )
    sim.contacts.clear()
    shared = SimpleNamespace(
        material=lambda name, color, metal=0, rough=0.45: sdk._material(stage, name, color, metal, rough)
    )
    state = SimpleNamespace(
        stage=stage,
        robots=joint_states(sim),
        tools=tools,
        button=button,
        keys=keys,
        volume=volume,
        control_positions=positions,
        touch=sim.contacts.touch,
        supported=sim.contacts.supported,
        key_press_policy=policy,
        initialization_physics_ticks=ticks,
        shared=shared,
        UsdShade=UsdShade,
        clothmesh=None,
        rack_contains=rack.contains,
        rack_support_z=support,
    )
    return sdk.PianoScene(spec, ctx, state)


BUILDERS = {
    "CP09": restoration,
    "CP01": kitchen,
    "CP02": kitchen,
    "CP03": kitchen,
    "CP04": kitchen,
    "CP10": arena,
    "DR3": motion.gate,
    "E1": motion.batches,
    "E2": stations.arithmetic,
    "CP08": stations.structure,
    "M1": stations.route,
    "DR1": stations.conveyor,
    "DR2": controls.panel,
    "S1": controls.carousel,
    "F1": controls.slider,
    "F2": controls.experiment,
    "PR3": precision.trace,
    "PR4": precision.cloth,
    "PR5": precision.stamp,
    "PR6": precision.dominos,
    "CP07": bridge,
    "CP05": keyboard,
    "P1": bakery,
    "DR4": tray,
    "CP06": balance,
    "M2": memory,
    "P2": stacking,
    "S2": navigation,
    "PR1": instrument,
    "PR2": instrument,
}
