"""CPU coverage for instance identity, host isolation and optional backend dependencies."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET

from support import ROOT

from m2a_server.backends.mujoco.assets import checked_model
from m2a_server.backends.mujoco.assembly import stock
from tools.make_package import matching_models
from tools.prepare_mujoco import integrate_clock
from tools.check_mujoco import indexed_cells


class ModelIndexTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.spec = self.folder / "layout.json"
        self.spec.write_text("{}")
        self.model = self.folder / "models" / "example"
        self.model.mkdir(parents=True)
        self.xml = self.model / "model.xml"
        self.xml.write_text("<mujoco/>")
        self.asset = self.model / "asset.png"
        self.asset.write_bytes(b"synthetic")
        self.row = dict(
            key="example",
            spec_sha256=hashlib.sha256(self.spec.read_bytes()).hexdigest(),
            files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.xml, self.asset)},
        )
        self.index = self.model.parent / "index.json"
        self.index.write_text(json.dumps({"train": self.row}))

    def test_exact_instance_and_layout_required(self):
        self.assertEqual(checked_model(self.model.parent, "train", self.spec), self.xml)
        with self.assertRaises(KeyError):
            checked_model(self.model.parent, "other", self.spec)
        self.spec.write_text('{"seed": 2}')
        with self.assertRaisesRegex(ValueError, "Layout hash"):
            checked_model(self.model.parent, "train", self.spec)

    def test_modified_xml_and_assets_fail_closed(self):
        for file in (self.xml, self.asset):
            with self.subTest(file=file):
                original = file.read_bytes()
                file.write_text("other")
                with self.assertRaisesRegex(ValueError, "asset mismatch"):
                    checked_model(self.model.parent, "train", self.spec)
                file.write_bytes(original)

    def test_outside_symlink_rejected_even_if_bytes_match(self):
        outside = self.folder / "asset.png"
        self.asset.rename(outside)
        self.asset.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "asset mismatch"):
            checked_model(self.model.parent, "train", self.spec)

    def test_host_overlay_has_only_read_only_simulator_mounts(self):
        package = self.folder / "official package"
        (package / "code" / "mind2act_eval").mkdir(parents=True)
        (package / "INSTANCE-MAP.json").write_text("[]")
        command = [
            sys.executable,
            str(ROOT / "harbor/make_host_compose.py"),
            "--mujoco",
            str(self.model.parent),
            "--package",
            str(package),
        ]
        data = json.loads(subprocess.check_output(command))
        self.assertEqual(list(data["services"]), ["simulator"])
        sim = data["services"]["simulator"]
        self.assertEqual(sim["environment"], {"M2A_BACKEND": "mujoco", "M2A_MJCF_DIR": "/models"})
        self.assertEqual(sim["volumes"], [f"{package}:/data:ro", f"{self.model.parent}:/models:ro"])
        self.assertNotIn("devices", sim)
        self.index.unlink()
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


class MigrationTests(unittest.TestCase):
    def test_clock_integrates_exact_ticks_without_changing_finer_models(self):
        for source, expected in [(500, 600), (480, 480), (960, 960)]:
            with self.subTest(source=source):
                xml = ET.fromstring(f'<mujoco><option timestep="{1 / source}"/></mujoco>')
                integrate_clock(xml)
                option = xml.find("option")
                self.assertEqual(option.get("integrator"), "implicitfast")
                self.assertAlmostEqual(float(option.get("timestep")) * (expected // 120), 1 / 120)
        with self.assertRaises(ValueError):
            integrate_clock(ET.fromstring('<mujoco><option timestep="0.003"/></mujoco>'))

    def test_stock_follows_full_schedule_and_keeps_robot_and_trays(self):
        root = ET.fromstring("""<mujoco><worldbody>
          <body name="kt_belt"><geom name="kt_surface"/></body>
          <body name="pie_0"><freejoint name="pie_0"/><geom name="pie_0_top"/></body>
          <body name="kt_mealtray"/><body name="left_link6"/>
        </worldbody></mujoco>""")
        stock(
            root,
            dict(
                items=[dict(kind="pie", source_xyz=[-i, 0, 1]) for i in range(5)],
                belt_y_m=0,
                belt_width_m=0.2,
                supply_spec=dict(budget_s=30, belt_speed_m_s=0.1, upstream_min_x=-5),
            ),
        )
        world = root.find("worldbody")
        self.assertEqual(len(world.findall("body")), 8)
        self.assertIsNotNone(world.find("body[@name='kt_mealtray']"))
        self.assertIsNotNone(world.find("body[@name='left_link6']"))
        last = world.find("body[@name='pie_4']")
        self.assertEqual(last.get("pos"), "-4.0 0.0 1.0")
        self.assertEqual(last.find("freejoint").get("name"), "pie_4")
        self.assertEqual(last.find("geom").get("name"), "pie_4_top")
        half_length = float(world.find("body/geom[@name='kt_surface']").get("size").split()[0])
        self.assertAlmostEqual(half_length, 4.85)

    def test_release_selection_requires_exact_clean_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            index = {"chosen": {"spec_sha256": "abc"}}
            (folder / "index.json").write_text(json.dumps(index))
            selected = dict(instance_id="chosen", spec_file_sha256="abc")
            rows = [
                selected,
                dict(selected, instance_id="unprepared"),
                dict(selected, spec_file_sha256="def"),
                dict(selected, mode="random"),
                dict(instance_id="chosen"),
            ]
            self.assertEqual(matching_models(rows, folder), [selected])

    def test_mujoco_entrypoint_rejects_variation_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {k: v for k, v in os.environ.items() if not k.startswith("M2A_")}
            env.update(M2A_TOKEN="test" * 8, M2A_BACKEND="mujoco", M2A_SPEC="layout.json",
                       M2A_ASSET_ROOT=tmp, M2A_LOG_DIR=tmp, M2A_OUTPUT=tmp, M2A_PYTHON=sys.executable)
            for flag in (dict(M2A_MODE="random"), dict(M2A_VARIATION_MANIFEST="variation.json")):
                with self.subTest(flag=flag):
                    result = subprocess.run(["bash", ROOT / "docker/sim/run.sh"], env=env | flag,
                                            capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("only supports clean layouts", result.stderr)

    def test_loopback_inventory_preserves_different_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "index.json").write_text(json.dumps({"a": {}, "b": {}}))
            rows = [dict(task="Task", difficulty="easy", instance_id=i) for i in "abc"]
            mapping = folder / "INSTANCE-MAP.json"
            mapping.write_text(json.dumps(rows))
            self.assertEqual(indexed_cells(folder, folder), [("Task/easy", "a"), ("Task/easy", "b")])
            mapping.write_text(json.dumps(rows[1:]))
            self.assertEqual(indexed_cells(folder, folder, cell="Task/easy"), [("Task/easy", "b")])
            self.assertEqual(indexed_cells(folder, folder, cell="Task/hard"), [])
            for invalid in (rows[1:], rows + rows):
                mapping.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    indexed_cells(folder, folder)
