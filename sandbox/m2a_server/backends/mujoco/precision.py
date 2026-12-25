"""Measured marker, cloth, stamp and domino inputs for the dataset's PR scenes."""

from collections import deque
import hashlib
import json
from types import SimpleNamespace

from mind2act_eval.sim.source_assets import source_file
import mujoco as mj
import numpy as np
from pxr import UsdGeom, Vt
from scipy.ndimage import map_coordinates

from .physics import Body


def trace(spec, ctx):
    from mind2act_eval.tasks.PR3 import scene as sdk
    from mind2act_eval.tasks.PR3.mechanism import marker, paths

    sdk.validate(spec)
    source_file(ctx.assets, "scene")
    sim = ctx.sim
    stage = sim.stage
    layout = sdk._layout()
    cfg = spec.config
    params = {k: cfg[k] for k in sdk.PATH_KEYS}
    stage.SetEditTarget(stage.GetRootLayer())
    selected = marker.select_level(stage, spec.difficulty)
    nodes = marker.author_marker(stage, selected, layout)
    stage.SetEditTarget(stage.GetSessionLayer())
    reference = paths.reference(dict(params, offset_xy_mm=list(params["offset_xy_mm"])))
    image = marker.write_reference_texture(ctx.output_dir / "PR3" / "reference_faint.png", reference)
    marker.bind_reference_texture(stage, selected, spec.difficulty, image.resolve())
    marker.add_station_physics(stage, selected, layout)
    top = layout["paper"]["top_z_m"]
    ink = marker.add_ink(stage, top, layout["ink"]["width_m"])
    sim.redraw = ("/World/LivePaperInk",)
    bodies = dict(marker=sim.bind(marker.MARKER, "pen"), nib=sim.bind(nodes["nib_body"], "nib"))
    sim.set_colliders()
    sim.colliders[sim.model.geom("paper").id] = marker.BOARD
    sim.colliders[sim.model.body("nib").geomadr[0]] = nodes["tip"]
    recorder = sdk.TipRecorder(
        spec.task_id,
        spec.instance_id,
        params,
        dict(top_z_m=top, center_y_m=layout["paper"]["center_xy_m"][1]),
        layout["ink"],
        cfg["direction_gate"],
        layout["normal_completion_settle_ticks"],
    )
    return sdk.TraceScene(spec, ctx, recorder, bodies, ink, nodes["tip"], marker.BOARD, layout)


def stamp(spec, ctx):
    from mind2act_eval.tasks.PR5 import scene as sdk
    from mind2act_eval.tasks.PR5.mechanism.contacts import ContactReadings
    from mind2act_eval.tasks.PR5.mechanism.visuals import Ink

    class Stamp(sdk.StampScene):
        def after_step(self, tick):
            tcps = {}
            for side, arm in sim.arms("link6").items():
                pose = sim.data.body(arm.id)
                tcps[side] = (pose.xpos + 0.145 * pose.xmat.reshape(3, 3)[:, 0]).tolist()
            emitted = self.recorder.record(tick, *self.body.get_world_pose(), tcps, self.contacts.snapshot())
            self.ink.add(emitted)

    paths = sdk.checked_inputs(spec, ctx.assets)
    sim = ctx.sim
    sim.additions = ("/World/Task/Marks",)
    body = sim.bind(sdk.STAMP, "instruments_StampA")
    case = sdk.to_json(spec.config["source_case"])
    setup = case["stamps"][0]
    body.set_world_pose([*setup["holder_xy"], 0.772], [1, 0, 0, 0])
    fixed = {}
    for i in range(sim.model.ngeom):
        name = sim.model.geom(i).name
        if name.startswith(("instruments_CardA", "instruments_HolderA", "instruments_Board")):
            fixed[name] = "/World/Task/" + name.split("_")[1]
    for i in range(sim.model.nmocap):
        sim.bind("/World/Task/Marks/Proxy" + str(i), f"instruments_ink{i}")
    sim.set_colliders(fixed)
    sim.colliders[sim.model.geom("instruments_StampA_Face").id] = sdk.STAMP + "/Face"
    sim.settle(120)
    contacts = ContactReadings()

    def refresh(readings):
        contacts.support_normals.clear()
        for pair, points in readings.items():
            sign = 1 if pair[0].startswith(sdk.STAMP + "/") else -1
            contacts.record(pair, [p[0] for p in points], max(sign * p[2][2] for p in points))

    sim.on_contacts = refresh
    ink = Ink(sim.stage, dict(clean=paths["ink_clean"], smeared=paths["ink_smeared"]), setup["card_xy"])
    recorder = sdk.Recorder(spec.task_id, spec.instance_id, case, trace_path=ctx.output_dir / "PR5" / "raw-trace.jsonl")
    return Stamp(spec, ctx, body, recorder, contacts, None, ink)


class DominoBodies:
    def __init__(self, sim, names):
        self.prim_paths = ["/World/Task/Objects/" + n for n in names]
        self.bodies = [sim.bind(p, p.split("/")[-1]) for p in self.prim_paths]

    def get_world_poses(self):
        return tuple(zip(*(b.get_world_pose() for b in self.bodies), strict=True))

    def get_velocities(self):
        return np.array([np.roll(b.velocity(), 3) for b in self.bodies])


def dominos(spec, ctx):
    from mind2act_eval.tasks.PR6 import scene as sdk
    from mind2act_eval.tasks.PR6.mechanism.contacts import Contacts

    sdk.validate(spec)
    source_file(ctx.assets, "station")
    sim = ctx.sim
    objects = DominoBodies(sim, spec.config["source_case"]["objects"])
    contacts = Contacts()
    sim.set_colliders({"mo_table": "/World/Table", "mo_post": "/World/Task/Post", "mo_hook": "/World/Task/Hook"})

    def refresh(readings):
        contacts.rows.clear()
        for ordered, points in readings.items():
            if not any(p.startswith("/World/Task/") for p in ordered):
                continue
            pair = tuple(sorted(ordered))
            sign = 1 if pair == ordered else -1
            contacts.rows[pair] = dict(
                pair=list(pair),
                active=True,
                points=[
                    dict(position=pos.tolist(), normal=(sign * normal).tolist(), separation=separation)
                    for _, separation, normal, pos in points
                ],
            )

    sim.on_contacts = refresh
    return sdk.DominoScene(spec, ctx, objects, contacts, None)


class Sheet:
    """Interpolate measured flex displacements on the USD surface's material grid."""

    def __init__(self, sim, initial):
        self.sim = sim
        self.initial = initial.astype(float)
        self.base = sim.data.flexvert_xpos.copy()
        self.n = int(np.sqrt(len(self.base)))
        if self.n < 2 or (self.n - 1) > 80 or 80 % (self.n - 1) or self.n**2 != len(self.base):
            raise ValueError("Invalid PR4 flex grid")
        stride = 80 // (self.n - 1)
        if not np.allclose(initial.reshape(81, 81, 3)[::stride, ::stride].reshape(-1, 3), self.base, atol=1e-6):
            raise ValueError("PR4 flex and surface origins do not match")
        self.coords = np.indices((81, 81), dtype=float).reshape(2, -1) / stride

    def surface(self):
        delta = (self.sim.data.flexvert_xpos - self.base).reshape(self.n, self.n, 3)
        return (
            self.initial
            + np.stack([map_coordinates(a, self.coords, order=1) for a in delta.transpose(2, 0, 1)], axis=1)
        ).astype(np.float32)


def cloth(spec, ctx):
    from mind2act_eval.tasks.PR4 import scene as sdk
    from mind2act_eval.tasks.PR4.mechanism import fold_layout
    from mind2act_eval.tasks.PR4.mechanism.support import capture_support
    from .scenes import joint_states

    sdk.validate_case_source(spec)
    sdk.validate(spec)
    source_file(ctx.assets, "station")
    sim = ctx.sim
    case = spec.config["source_case"]
    origin = case["origin"]
    path = origin["body_path"]
    mesh = UsdGeom.Mesh(sim.stage.GetPrimAtPath(path))
    initial = np.array(mesh.GetPointsAttr().Get(), np.float32)
    if initial.shape != (6561, 3) or hashlib.sha256(initial.tobytes()).hexdigest() != case["initial_points_sha256"]:
        raise ValueError("PR4 cloth geometry mismatch")
    triangles = np.array(mesh.GetFaceVertexIndicesAttr().Get(), np.int32).reshape(-1, 3)
    sheet = Sheet(sim, initial)
    support = capture_support(sim.stage, origin)
    contacts = sdk.Contacts()
    sim.colliders = ["/World/Task/" + sim.model.geom(i).name for i in range(sim.model.ngeom)]
    for root, name in sim.paths.items():
        b = sim.model.body(name)
        for i in range(b.geomadr[0], b.geomadr[0] + b.geomnum[0]):
            sim.colliders[i] = root + "/" + sim.model.geom(i).name

    def sync():
        points = sheet.surface()
        sim.deform[path] = points
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points)))

    def refresh(readings):
        for pair, points in readings.items():
            contacts.rows[tuple(sorted(pair))] = np.sum([p[0] for p in points], axis=0).tolist()

    recent = deque(maxlen=360)
    history = []
    converged = False
    for tick in range(1, 7201):
        mj.mj_step(sim.model, sim.data, nstep=sim.steps)
        if sim.data.warning.number.any():
            raise RuntimeError("Cloth initialization failed")
        recent.append(sheet.surface())
        if tick >= 1440 and tick % 120 == 0:
            span = float(np.linalg.norm(np.stack(recent) - recent[-1], axis=2).max())
            history.append(dict(tick=tick, motion_m=span))
            if span < 0.0015:
                converged = True
                break
    mj.mj_forward(sim.model, sim.data)
    sim.after_physics = sync
    sim.on_contacts = refresh
    sync()
    settled = sheet.surface()
    rear = (
        fold_layout.diagonal(81)["stationary_ids"] if spec.difficulty == "medium" else np.arange(81 * 40, len(initial))
    )
    drift = float(np.quantile(np.linalg.norm((settled - initial)[rear, :2], axis=1), 0.95))
    receipt = dict(
        source_settle_converged=converged,
        history=history,
        rear_drift_p95_m=drift,
        rear_min_z_m=float(settled[rear, 2].min()),
        qualification_gate_added=False,
    )
    directory = ctx.output_dir / "PR4"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "mujoco-flex.json").write_text(
        json.dumps(
            dict(
                physics_nodes=len(sheet.base),
                surface_nodes=len(initial),
                interpolation="bilinear displacement",
                settling=receipt,
            ),
            allow_nan=False,
        )
    )
    views = {side.title() + "/link" + str(i): Body(sim, f"{side}_link{i}") for side in sim.q for i in (6, 7, 8)}
    return sdk.ClothScene(
        spec,
        ctx,
        mesh,
        initial,
        settled,
        triangles,
        sdk.collision_hulls(sim.stage),
        views,
        joint_states(sim),
        SimpleNamespace(max_simulation_nodes_per_body=len(sheet.base)),
        contacts,
        None,
        receipt,
        support,
    )
