"""Measured tray transport and gate sweeps."""

import itertools
import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from pxr import UsdGeom, Gf
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .physics import Body, Joint, Subscription
from .authoring import author


class ItemView:
    def __init__(self, bodies):
        self.bodies = bodies
        self.count = len(bodies)

    def get_transforms(self):
        return np.array([np.r_[p, np.roll(q, -1)] for p, q in (b.get_world_pose() for b in self.bodies)])


class Carrier:
    def __init__(self, sim, index, origin):
        self.body = sim.bind("/World/Carriers/Batch" + str(index), "tray" + str(index))
        self.origin = origin
        self.joint = sim.data.joint("slide" + str(index))
        self.target = self.body.get_world_pose()[0][0]

    def get_transforms(self):
        return np.array([np.r_[self.body.get_world_pose()[0] + self.origin, 0.0, 0.0, 0.0, 1.0]])

    def set_kinematic_targets(self, poses, indices):
        self.target = poses[0, 0]
        self.joint.qvel[0] = (self.target - self.body.get_world_pose()[0][0]) * 120


def batches(spec, ctx):
    from mind2act_eval.tasks.E1 import scene as sdk
    from mind2act_eval.tasks.E1.validation_inputs import validate
    from mind2act_eval.tasks.E1.submission import submission_height_bounds

    if spec.instance_id.startswith("VAL-E1-") or "clean_validation_authority" in spec.config:
        validate(spec, ctx.assets)
    sdk.require_physics_hz(spec)
    sim = ctx.sim
    stage = sim.stage
    manifest, plan, scene_path = [sdk._load(ctx, k) for k in ("manifest", "plan", "scene")]
    intervals = sdk.stage_prep.compute_visible_intervals(stage, manifest)
    with author(stage):
        tr = sdk.build_transport(stage, manifest, plan, str(scene_path), intervals)
    bounds = submission_height_bounds(plan, manifest["station"])
    objects, initial, offsets, ops = {}, {}, {}, {}
    tr.carriers, tr.item_views, tr.visual_ops = [], [], []
    origin = np.r_[0.0, manifest["case"]["layout"]["carrier_center"][1:]]
    for i, batch in enumerate(manifest["rounds"]):
        carrier = Carrier(sim, i, origin)
        tr.carriers.append(carrier)
        tr.visual_ops.append(UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/Task/Batch{i}")).GetOrderedXformOps()[0])
        row = []
        for j, item in enumerate(batch["items"]):
            path = item["prim_path"]
            b = objects[path] = sim.bind(path, f"b{i}_item{j}")
            row.append(b)
            p, q = b.get_world_pose()
            pos = p - [tr.initial_x[i], 0, 0.004]
            initial[path] = (pos, q)
            xy = np.array(item["center_xy_world"])
            xy[0] -= batch["observation_center_offset_x"]
            offsets[path] = (
                Rotation.from_quat(np.roll(q, -1))
                .inv()
                .apply(np.r_[xy, item["bottom_z_world"] + item["dimensions_m"][2] / 2] - pos)
            )
            op = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0]
            ops[path] = (op, np.linalg.inv(sim.initial[b.id]) @ np.array(op.Get()).T)
        tr.item_views.append(ItemView(row))
    tr.targets = [c.get_transforms() for c in tr.carriers]
    sim.set_colliders()
    for i, floor in enumerate(tr.submission_floors):
        if floor:
            sim.colliders[sim.model.geom(f"b{i}_submit_floor").id] = floor
    sim.dynamic_roots = ("/World/Task/Batch", "/World/Items/Batch")
    sim.usd_motion = ("/World/Items/Batch",)
    arms = tuple(spec.config["robot_rest"][:6])
    tr.settle(lambda: sim.apply(sdk.Action(arms, arms, 1.0, 1.0)), sim.step)
    evidence = sdk.Evidence(manifest["private_answer_identities"], spec.difficulty)
    scene = sdk.EScene(spec, ctx, stage, manifest, tr, intervals, objects, initial, offsets, bounds, evidence)

    def refresh(readings):
        scene.contact_pairs = {tuple(sorted(pair)): dict(active=True) for pair in readings}
        transforms = sim.transforms()
        for path, (op, offset) in ops.items():
            op.Set(Gf.Matrix4d((transforms[objects[path].id] @ offset).T.tolist()))

    scene._subscription = Subscription(sim, refresh)
    return scene


def vertices(model, i):
    g = model.geom(i)
    if g.type[0] == mj.mjtGeom.mjGEOM_BOX:
        local = np.array(list(itertools.product((-1.0, 1.0), repeat=3))) * g.size
    elif g.type[0] == mj.mjtGeom.mjGEOM_MESH:
        index = g.dataid[0]
        start = model.mesh_vertadr[index]
        local = model.mesh_vert[start : start + model.mesh_vertnum[index]]
        local = local[ConvexHull(local).vertices]
    else:
        raise ValueError("Unsupported gate collider")
    return Rotation.from_quat(np.roll(g.quat, -1)).apply(local) + g.pos


def capture_geometry(sim, source, gates, doors, contacts):
    """Use MuJoCo's active collision hulls for the SDK sweep and withdrawal checks."""
    from mind2act_eval.tasks.DR3.capture import Capture
    from mind2act_eval.tasks.DR3.geometry import MEASUREMENT_CONTRACT

    class GateCapture(Capture):
        def __init__(self):
            self.gate_getters = {k: (lambda j=j: j.get_joint_positions()[0]) for k, j in doors.items()}
            self.bodies = {}
            self.previous_poses = self.previous_tick = None
            self.subscription_active = sim.on_contacts is not None
            self.contact_errors = contacts.errors
            self.contact_report_counter = contacts.counter
            self.audit = dict(
                last_begin_step=-1,
                last_sample_tick=None,
                last_sample_time_s=None,
                before_step_count=0,
                sample_count=0,
                errors=[],
            )

    cap = GateCapture()
    m = sim.model
    roots = {v: k for k, v in sim.paths.items()}
    paths = []
    definitions = {}
    expected = []
    represented = []
    for i, bid in enumerate(m.geom_bodyid):
        if not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        path = sim.colliders[i]
        paths.append(path)
        root = roots.get(m.body(bid).name, "")
        if not root.startswith(("/World/Robot", "/World/Task/Item")):
            continue
        expected.append(path)
        cap.bodies[root] = Body(sim, m.body(bid).name)
        points = vertices(m, i).tolist()
        side = next((s for s in ("Left", "Right") if "Robot" + s in root), None)
        row = definitions.setdefault(
            root,
            dict(
                role="robot" if side else "item",
                arm=side,
                gripper=root.endswith(("link6", "link7", "link8", "camera", "camera_base")),
                vertices=[],
                collision_parts=[],
                colliders=[],
                vertices_are_actual_collision_points=True,
                rigid_scale=[1.0, 1.0, 1.0],
                representation="conservative_convex_enclosure",
            ),
        )
        row["vertices"].extend(points)
        row["colliders"].append(path)
        row["collision_parts"].append(
            dict(vertices=points, source_path=path, approximation_source_path=path, approximation="convexHull")
        )
        represented.append(path)
    reports = []
    for root, row in definitions.items():
        hull = ConvexHull(row["vertices"])
        row["origin_in_actual_collision_hull"] = bool(np.all(hull.equations[:, -1] <= 1e-8))
        reports.append(
            dict(
                body=root,
                enabled=cap.subscription_active,
                threshold=0.0,
                qualified=cap.subscription_active and bool(row["colliders"]),
            )
        )
    tray = m.geom("mo_tray")
    origin = tray.pos + [0.0, 0.0, tray.size[2]]
    xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * tray.size[:2]
    tray_paths = [p for p in paths if "/Tray/" in p]
    gate_paths = [p for p in paths if "/Gate/" in p]
    if not tray_paths or not gate_paths:
        raise ValueError("Missing gate/tray collision shapes")
    cap.manifest = dict(
        schema="dr3-collision-pose-evidence-v2",
        physics_dt_s=1 / 120,
        native_runtime_validated=False,
        tray_region_qualified=bool(tray.type[0] == mj.mjtGeom.mjGEOM_BOX),
        qualification_status="pending_native_geometry_contact_and_sweep_validation",
        contact_report_bodies=reports,
        bodies=definitions,
        coverage=dict(
            expected_colliders=sorted(expected),
            represented_colliders=sorted(represented),
            missing_colliders=sorted(set(expected) - set(represented)),
        ),
        item_root="/World/Task/Item",
        gates=gates,
        gate_colliders=gate_paths,
        frame_colliders=[p for p in paths if "/Frame/" in p],
        tray_colliders=tray_paths,
        structural_contact_pairs=[list(pair) for pair in itertools.combinations(paths, 2) if cap._structural(*pair)],
        thresholds=dict(contact_impulse_ns=1e-5, support_normal_z=0.9, motion_epsilon_m=1e-6),
        tray=dict(
            origin=origin.tolist(),
            low=[*xy.min(axis=0), 0.0],
            high=[*xy.max(axis=0), source["SZ"][2]],
            floor_triangles_xy=xy[[[0, 1, 2], [0, 2, 3]]].tolist(),
            provenance="MuJoCo tray floor top face",
        ),
        motion_contract=MEASUREMENT_CONTRACT,
        measurement_contract=MEASUREMENT_CONTRACT,
        full_rotation_is_scoring_precondition=False,
        intra_step_continuous_trajectory_claimed=False,
    )
    return cap


def gate(spec, ctx):
    from mind2act_eval.tasks.DR3 import scene as sdk
    from mind2act_eval.sim.source_assets import source_file

    sdk.validate(spec)
    source_file(ctx.assets, "station")
    sim = ctx.sim
    source = spec.config["source_case"]
    item = sim.bind("/World/Task/Item", "eraser")
    item.set_world_pose(source["SOURCE"], [1.0, 0.0, 0.0, 0.0])
    schedules = sdk.gates(source, spec.difficulty)
    doors = {}
    for name in schedules:
        root = "/World/Task/Gate" + ("" if name == "single" else "/" + name)
        sim.bind(root + "/Slider", "mo_gate_" + name)
        doors[name] = Joint(sim, "mo_gate_" + name)
    sim.set_colliders(
        {
            g: "/World/Task/Tray"
            if g.startswith("mo_tray")
            else "/World/Worktable"
            if g == "mo_table"
            else "/World/Task/Frame"
            for g in (sim.model.geom(i).name for i in range(sim.model.ngeom))
        }
    )
    contacts = sdk.ContactSamples()

    def refresh(readings):
        contacts.rows.clear()
        for pair, points in readings.items():
            contacts.counter[0] += 1
            contacts.rows[tuple(sorted(pair))] = sdk.contact_measurement(
                pair, [SimpleNamespace(impulse=p[0], normal=p[2]) for p in points]
            )

    sub = Subscription(sim, refresh)

    def drive(time):
        for name, program in schedules.items():
            sim.data.actuator("mo_gate_" + name).ctrl[0] = (
                sdk.single_target(time, source) if program is None else program.target(time)
            )

    class Gate(sdk.GateScene):
        def before_step(self, tick):
            if tick != len(self.rows):
                raise ValueError("DR3 before-step clock mismatch")
            self.capture.begin_step(tick - 1)
            drive((tick - 1 + spec.config["phase_ticks"]) / 120)

    sim.settle(120)
    for i in range(spec.config["phase_ticks"]):
        drive(i / 120)
        sim.step()
    cap = capture_geometry(sim, source, sdk.gate_definitions(source, spec.difficulty), doors, contacts)
    scene = Gate(spec, ctx, item, doors, schedules, contacts, sub, cap)
    (ctx.output_dir / "dr3-initialization.json").write_text(json.dumps(scene.result_metadata()))
    return scene
