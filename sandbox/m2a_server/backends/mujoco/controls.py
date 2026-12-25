"""Panel, slider, counter and carousel mechanisms."""

import json
from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom
from scipy.spatial.transform import Rotation

from .physics import Joint, report_pairs


def panel(spec, ctx):
    from mind2act_eval.tasks.DR2 import scene as sdk, mechanism

    sim = ctx.sim
    lay = sdk.layout()
    if spec.config["press_window_s"] != lay["press_window_s"][spec.difficulty]:
        raise ValueError("Unexpected DR2 press window")
    base = "/World/CallPanel/"
    sim.bind(base.rstrip("/"), "btn_panel")
    rings = []
    roots = []
    buttons = []
    for i in range(lay["buttons"]):
        UsdGeom.Imageable(sim.stage.GetPrimAtPath(base + f"Label{i}")).MakeInvisible()
        rings.append(base + f"Ring{i}")
        path = base + f"Button{i}/Asset/" + lay["button_body"]
        roots.append(path)
        sim.bind(path, f"btn_key{i}")
        buttons.append(Joint(sim, f"btn_key{i}"))
    sim.dynamic_roots = tuple(rings)
    sim.set_colliders()
    clock = sdk.make_clock(spec, lay)
    contacts = sdk.ContactTable()
    sim.on_contacts = lambda rows: report_pairs(rows, contacts.pairs, contacts.report)
    recorder = sdk.Recorder(
        lambda: [float(j.get_joint_positions()[0]) for j in buttons],
        lambda: [any(contacts.touch(p, robot_only=True, link=link) for link in lay["finger_links"]) for p in roots],
        clock,
    )
    mechanism.set_rings(sim.stage, rings, None, lay)
    return sdk.ButtonScene(spec, ctx, recorder, clock, contacts, None, sim.stage, rings, lay)


def slider(spec, ctx):
    from mind2act_eval.tasks.F1 import scene as sdk, mechanism
    from mind2act_eval.tasks.F1.space import slider_xy
    from mind2act_eval.contracts import Action

    cfg = spec.config
    if spec.instance_id.startswith("VAL-F1-reuse-") or cfg.get("gap_composition_authority") == "gap-composition-v1":
        from mind2act_eval.gap_composition_inputs import validate as validate_gap

        validate_gap(spec, ctx.assets)
    if spec.instance_id.startswith("VAL-F1-gap-") or "clean_validation_authority" in cfg:
        from mind2act_eval.tasks.F1.validation_inputs import validate

        validate(spec, ctx.assets)
    sdk.require_baseline_clock(spec.clock)
    lay = sdk.layout()
    sim = ctx.sim
    stage = sim.stage
    case, protocol = map(sdk.plain, (cfg["case"], cfg["protocol"]))
    support = float(cfg["support_z"])
    mechanism.lift_easy_rail(stage, case["space"], support, lay)
    motion = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Slider")).GetOrderedXformOps()[0]
    goal = UsdGeom.Imageable(stage.GetPrimAtPath("/World/Target"))
    goal.MakeInvisible()
    sim.dynamic_roots = ("/World/Slider", "/World/Target")
    sim.bind("/World/SliderProxy", "btn_slider")
    buttons = {}
    for i, b in enumerate(case["buttons"]):
        sim.bind(f"/World/Button{b}/Asset/E_button_01_13", f"btn_key{i}")
        buttons[b] = Joint(sim, f"btn_key{i}", sign=-1.0)
    sim.set_colliders()
    contacts = sdk.ContactTable(lay["finger_links"])
    rest = np.radians(lay["home_joints_deg"]).tolist()
    sim.settle(lay["warmup_ticks"], Action(rest, rest, 0.0, 0.0))
    sim.on_contacts = lambda rows: report_pairs(rows, contacts.pairs, contacts.report)
    initial = {b: float(a.get_joint_positions()[0]) for b, a in buttons.items()}
    slider = sdk.Slider(case, lay, protocol["press_threshold_m"], protocol["release_threshold_m"])
    z = mechanism.slider_world_z(case, support, lay)
    xy = slider_xy(case["layout"], case["space"], case["execution"]["target"], lay["slider_end_margin_m"])
    mechanism.align_target(stage, (*xy, z))
    motion.Set(Gf.Vec3d(*slider.xy_world(), z))

    def move():
        sim.data.mocap_pos[sim.model.body("btn_slider").mocapid[0]] = motion.Get()

    sim.before_physics = move
    hold = round(case["timing"]["hold_seconds"] * 120)
    return sdk.SliderScene(
        spec,
        ctx,
        dict(
            case=case,
            protocol=protocol,
            lay=lay,
            buttons=buttons,
            initial=initial,
            contacts=contacts,
            subscription=None,
            slider=slider,
            motion=motion,
            goal=goal,
            slider_z=z,
            judge=sdk.Judge(case, protocol, lay),
            timeline=sdk.Timeline(slider, lay, hold),
        ),
    )


def experiment(spec, ctx):
    from mind2act_eval.tasks.F2 import scene as sdk
    from mind2act_eval.sim.source_assets import asset_bytes
    from .scenes import task_contacts

    source, c, start, receipt = sdk.validate(spec, ctx)
    if receipt is not None:
        raw = asset_bytes(ctx.assets, "source_receipt")
        path = Path(ctx.output_dir) / "private" / "F2" / "source-origin.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("F2 source receipt mismatch")
        path.write_bytes(raw)
        receipt = dict(receipt, path=str(path))
    sim = ctx.sim
    bodies = {name: sim.bind(sdk.OBJECT_ROOT + name, name) for name in c["objects"]}
    cap = sim.bind(sdk.CAP, "obj_btn")
    sim.dynamic_roots = ("/World/Task/Design/Count",)
    sim.bind(sim.dynamic_roots[0], "counter")
    sim.set_colliders({"obj_base": sdk.BUTTON_ROOT})
    button = Joint(sim, "press", c["button"]["initial_joint_positions_m"], -1.0)
    contacts = sdk.Manifolds()

    def refresh(readings):
        current = task_contacts(readings)
        for pair in sorted(current.keys() | contacts.details.keys()):
            points = [{k: v for k, v in p.items() if k != "impulse"} for p in current.get(pair, [])]
            contacts.events.append(
                dict(
                    pair=list(pair),
                    active=bool(points),
                    contact_count=len(points),
                    min_separation_m=min((p["separation"] for p in points), default=1.0),
                    points=points,
                )
            )
            contacts.pairs[pair] = bool(points)
            if points:
                contacts.details[pair] = points
            else:
                contacts.details.pop(pair, None)

    sim.on_contacts = refresh
    return sdk.ExperimentScene(spec, ctx, source, c, start, receipt, bodies, button, cap, contacts)


def carousel(spec, ctx):
    from mind2act_eval.tasks.S1 import scene as sdk
    from mind2act_eval.tasks.S1.validation_inputs import validate

    class Carousel(sdk.SScene):
        def before_step(self, tick):
            self.tick = tick
            self.phase, visible, angles = sdk.schedule(tick - 1, self.cfg, self.T, self.gap)
            self.angles.update(angles)
            self._set_cue(visible)
            if self.phase == "execution" and self.execution_start_step is None:
                self.execution_start_step = tick - 1
            sim.data.actuator("mo_spin").ctrl[0] = self.angles[self.names[0]]

    if spec.instance_id.startswith("VAL-S1-") or "clean_validation_authority" in spec.config:
        validate(spec, ctx.assets)
    sdk.require_physics_hz(spec)
    sim = ctx.sim
    manifest = json.loads(Path(ctx.assets.resolve("manifest")).read_text())
    tables = {t["name"]: t for t in manifest["tables"]}
    sim.dynamic_roots = tuple(t["target_floor_prim"] for t in tables.values())
    blocks = {k: sim.bind(t["block_prim"], k) for k, t in tables.items()}
    table = next(iter(tables.values()))
    rotor = sim.bind(table["rotor_root"] + "/rotor", "mo_rotor")
    offsets = {}
    for k, b in blocks.items():
        p, q = b.get_world_pose()
        offsets[k] = Rotation.from_quat(np.roll(q, -1)).inv().apply(np.array(tables[k]["block_center_world"]) - p)
    sim.set_colliders()
    root = table["target_floor_prim"].rsplit("/", 2)[0]
    for i in range(len(table["pad_local_xy"])):
        sim.colliders[sim.model.geom(f"mo_slot{i}").id] = f"{root}/tray{i}/floor"
    paths = [t["block_prim"] for t in tables.values()]
    tracker = sdk.SPlacementReleaseTracker({p: p for p in paths})
    scene = Carousel(
        spec,
        ctx,
        sim,
        sim.stage,
        tables,
        blocks,
        Joint(sim, "mo_joint"),
        rotor,
        offsets,
        sdk.CarouselLedger(paths),
        tracker,
        sdk.timeline_config(spec),
        support_z=manifest["station"]["world_support_z"],
    )

    def refresh(readings):
        current = {tuple(sorted(pair)) for pair in readings}
        events = [
            dict(colliders=list(pair), active=pair in current) for pair in sorted(current | scene.contact_pairs.keys())
        ]
        scene.contact_pairs = {pair: dict(active=True) for pair in current}
        tracker.observe(scene.tick - 1, events)

    arms = tuple(spec.config["robot_rest"][:6])
    sim.settle(sdk.WARMUP_TICKS, sdk.Action(arms, arms, 1.0, 1.0))
    sim.on_contacts = refresh
    return scene
