"""CPU tests of the Harbor task pack: the verifier, finalize.sh, the task maker, the host compose file,
and what the template lets into the agent's container. No Docker, no Harbor, no GPU.

The whole pack is only exercised end to end on the GPU machine.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
import zipfile

from support import ROOT, wait_until

sys.path.insert(0, str(ROOT / "harbor"))
sys.path.insert(0, str(ROOT / "tools"))

import make_host_compose  # noqa: E402
import make_package  # noqa: E402
import make_task  # noqa: E402

TEMPLATE = ROOT / "harbor" / "template"
CLIENT = ROOT / "docker" / "client"
SIMULATOR = ROOT / "docker" / "sim"
GRADE = TEMPLATE / "tests" / "grade.py"
FINALIZE = SIMULATOR / "finalize.sh"
SECRET = "LAYOUT-ONLY-7f3a"
LAYOUT = {"task_id": "PR5", "instance_id": "PR5-easy-train-999-test", "difficulty": "easy",
          "config": {"instruction": "Stamp the paper inside the blue frame.\n"}, "hidden": SECRET}


def toml_section(text, name):
    """The lines of one [section] of a small TOML file, without a TOML parser (Python 3.10 has none)."""
    body = text.split(f"\n[{name}]\n", 1)[1]
    return body.split("\n[", 1)[0]


class GradeTest(unittest.TestCase):
    def grade(self, outcome=None, raw=None, details=None, stale=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        runs, logs = Path(tmp.name) / "runs", Path(tmp.name) / "logs"
        (runs / "episode").mkdir(parents=True)
        logs.mkdir()
        if stale:
            (logs / "reward.txt").write_text("1.0\n")
        if outcome is not None or raw is not None:
            (runs / "outcome.json").write_text(raw if raw is not None else json.dumps(outcome))
        if details is not None:
            (runs / "episode" / "score.json").write_text(json.dumps(details))
        done = subprocess.run([sys.executable, "-I", str(GRADE), str(runs), str(logs)],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        reward = logs / "reward.txt"
        return (reward.read_text() if reward.exists() else None), json.loads((logs / "grade.json").read_text())

    def test_a_valid_episode_gives_score_over_100_with_partial_credit(self):
        for score, reward in ((100, "1.0\n"), (15, "0.15\n"), (0, "0.0\n"), (7.5, "0.075\n")):
            with self.subTest(score=score):
                self.assertEqual(self.grade({"valid": True, "score": score})[0], reward)
        _, grade = self.grade({"valid": True, "score": 30}, details={"value": 30, "components": {"stamped": True}})
        self.assertEqual(grade["score_details"]["components"], {"stamped": True})

    def test_no_result_or_an_invalid_one_gives_no_reward_at_all(self):
        cases = {"no outcome": {}, "invalid": {"outcome": {"valid": False, "score": None, "error": "sim crashed"}},
                 "not json": {"raw": "{"}, "nan": {"raw": '{"valid": true, "score": NaN}'},
                 "string score": {"outcome": {"valid": True, "score": "100"}},
                 "bool score": {"outcome": {"valid": True, "score": True}},
                 "valid is not true": {"outcome": {"valid": 1, "score": 100}}}
        for name, case in cases.items():
            with self.subTest(case=name):
                reward, grade = self.grade(**case, stale=True)
                self.assertIsNone(reward)
                self.assertIn("error", grade)


class FinalizeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs, self.logs = Path(tmp.name) / "runs", Path(tmp.name) / "logs"
        self.runs.mkdir()
        self.logs.mkdir()
        (self.logs / "server.log").write_text("server says hello\n")

    def finalize(self):
        env = {**os.environ, "M2A_RUNS": str(self.runs), "M2A_LOG_DIR": str(self.logs), "M2A_FINALIZE_POLL_S": "0.01"}
        started = time.monotonic()
        done = subprocess.run(["bash", str(FINALIZE)], env=env, capture_output=True, text=True, timeout=60)
        return done.returncode, done.stderr, time.monotonic() - started

    def server(self, script):
        process = subprocess.Popen([sys.executable, "-c", script, str(self.runs)])
        self.addCleanup(process.wait, 10)
        self.addCleanup(process.kill)
        (self.logs / "server.pid").write_text(f"{process.pid}\n")
        return process

    def test_it_asks_for_the_result_and_waits_for_it(self):
        self.server("import pathlib, sys, time\n"
                    "runs = pathlib.Path(sys.argv[1])\n"
                    "while not (runs / 'finalize.request').exists(): time.sleep(.01)\n"
                    "time.sleep(.2); (runs / 'finalized').write_text('complete')\n"
                    "time.sleep(60)\n")
        code, _, _ = self.finalize()
        self.assertEqual(code, 0)
        self.assertEqual((self.runs / "server-stdout.log").read_text(), "server says hello\n")

    def test_a_dead_server_is_not_waited_for(self):
        for name, make in (("exited and reaped", self.reaped), ("zombie", self.zombie)):
            with self.subTest(server=name):
                (self.logs / "server.pid").write_text(f"{make()}\n")
                code, stderr, seconds = self.finalize()
                self.assertEqual(code, 1)
                self.assertIn("server process is gone", stderr)
                self.assertLess(seconds, 1.)

    def test_a_server_that_never_answers_gives_up_after_150_polls(self):
        self.server("import time; time.sleep(60)")
        code, stderr, _ = self.finalize()
        self.assertEqual(code, 1)
        self.assertIn("no result", stderr)
        self.assertTrue((self.runs / "finalize.request").exists())

    def reaped(self):
        process = subprocess.Popen(["true"])
        process.wait()
        return process.pid

    def zombie(self):
        process = subprocess.Popen(["true"])
        self.addCleanup(process.wait)
        wait_until(lambda: Path(f"/proc/{process.pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z",
                   what="the child to become a zombie")
        return process.pid


class MakeTaskTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.package = self.folder / "some-package"
        (self.package / "code" / "mind2act_eval").mkdir(parents=True)
        (self.package / "scene").mkdir()
        self.layout = self.package / "easy" / "train" / "layouts" / "PR5-easy-train-999-test.json"
        self.layout.parent.mkdir(parents=True)
        self.layout.write_text(json.dumps(LAYOUT))
        self.out = self.folder / "task"

    def make(self, *extra):
        with mock.patch.object(make_task.shutil, "which", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            return make_task.main(["--layout", str(self.layout), "--out", str(self.out), *extra])

    def files(self):
        return {path.relative_to(self.out).as_posix() for path in self.out.rglob("*") if path.is_file()}

    def test_a_task_without_a_demonstration(self):
        self.assertEqual(self.make(), 0)
        self.assertEqual(self.files(), {"instruction.md", "task.toml", "environment/docker-compose.yaml",
                                        "tests/Dockerfile", "tests/grade.py", "tests/test.sh"})
        for name in self.files():
            text = (self.out / name).read_text()
            self.assertNotIn("{{", text, name)
            self.assertNotIn(SECRET, text, f"{name} carries the layout itself")
        compose = (self.out / "environment" / "docker-compose.yaml").read_text()
        self.assertIn("M2A_SPEC: /data/easy/train/layouts/PR5-easy-train-999-test.json", compose)
        self.assertIn("M2A_ASSET_ROOT: /data/scene", compose)
        self.assertIn("M2A_ALLOW_JOINTS: ${M2A_ALLOW_JOINTS:-0}", compose)
        self.assertIn("Stamp the paper inside the blue frame.", (self.out / "instruction.md").read_text())
        task = (self.out / "task.toml").read_text()
        self.assertIn("timeout_sec = 1800.0", toml_section(task, "agent"))
        self.assertIn('docker_image = "m2a-client:latest"', toml_section(task, "environment"))
        self.assertTrue((self.out / "tests" / "test.sh").stat().st_mode & stat.S_IXUSR)

    def test_a_task_with_a_demonstration_another_image_and_timeout(self):
        rows = self.folder / "rows.json"
        rows.write_text("[[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1]]")
        self.make("--rows", str(rows), "--client-image", "m2a-client:abc123", "--agent-timeout-s", "60")
        self.assertTrue({"solution/rows.json", "solution/solve.sh"} <= self.files())
        self.assertTrue((self.out / "solution" / "solve.sh").stat().st_mode & stat.S_IXUSR)
        task = (self.out / "task.toml").read_text()
        self.assertIn('docker_image = "m2a-client:abc123"', toml_section(task, "environment"))
        self.assertIn("timeout_sec = 60.0", toml_section(task, "agent"))

    def test_the_package_is_found_by_its_shape_or_given(self):
        nested = self.folder / "nested"
        (nested / "code" / "mind2act_eval").mkdir(parents=True)
        (nested / "scene").mkdir()
        layout = nested / "inner" / "layout.json"
        layout.parent.mkdir()
        layout.write_text(json.dumps(LAYOUT))
        with contextlib.redirect_stdout(io.StringIO()):
            make_task.main(["--layout", str(layout), "--out", str(self.out)])
        self.assertIn("M2A_SPEC: /data/inner/layout.json", (self.out / "environment" / "docker-compose.yaml").read_text())
        other = self.folder / "other"
        with contextlib.redirect_stdout(io.StringIO()):
            make_task.main(["--layout", str(layout), "--package", str(self.folder), "--out", str(other)])
        self.assertIn("M2A_SPEC: /data/nested/inner/layout.json", (other / "environment" / "docker-compose.yaml").read_text())

    def test_a_package_made_from_the_release_gives_each_layout_its_asset_root(self):
        package = self.folder / "released"
        (package / "code" / "mind2act_eval").mkdir(parents=True)
        layout = package / "validation" / "PR5" / "payload" / "specs" / "easy" / "VAL_PR5_easy_001.json"
        layout.parent.mkdir(parents=True)
        layout.write_text(json.dumps(LAYOUT))
        rows = [{"instance_id": "VAL_PR5_easy_001", "spec": "validation/PR5/payload/specs/easy/VAL_PR5_easy_001.json",
                 "asset_root": "validation/PR5/payload"}]
        (package / "INSTANCE-MAP.json").write_text(json.dumps(rows))
        with contextlib.redirect_stdout(io.StringIO()):
            make_task.main(["--layout", str(layout), "--out", str(self.out)])
        compose = (self.out / "environment" / "docker-compose.yaml").read_text()
        self.assertIn("M2A_SPEC: /data/validation/PR5/payload/specs/easy/VAL_PR5_easy_001.json", compose)
        self.assertIn("M2A_ASSET_ROOT: /data/validation/PR5/payload\n", compose)
        unlisted = layout.with_name("unlisted.json")
        unlisted.write_text(json.dumps(LAYOUT))
        with self.assertRaisesRegex(SystemExit, "not listed"):
            make_task.main(["--layout", str(unlisted), "--out", str(self.folder / "other")])

    def test_refusals(self):
        self.out.mkdir()
        (self.out / "old").touch()
        with self.assertRaisesRegex(SystemExit, "not empty"):
            self.make()
        outside = self.folder / "elsewhere.json"
        outside.write_text(json.dumps(LAYOUT))
        with self.assertRaisesRegex(SystemExit, "data package"):
            make_task.main(["--layout", str(outside), "--out", str(self.folder / "other")])

    def test_empty_static_instruction_falls_back_to_spec_guidance(self):
        dynamic_layout = {
            "task_id": "CP07",
            "instance_id": "seed000",
            "difficulty": "medium",
            "config": {},
        }
        self.layout.write_text(json.dumps(dynamic_layout))
        self.assertEqual(self.make(), 0)
        text = (self.out / "instruction.md").read_text()
        self.assertIn("GET /spec", text.splitlines()[0])
        self.assertEqual(make_task.default_task_name(dynamic_layout), "CP07_medium_seed000")
        self.assertEqual(make_task.default_task_name(LAYOUT), "PR5-easy-train-999-test")

    def test_duplicate_bare_instance_ids_generate_distinct_default_task_dirs(self):
        package = self.folder / "cp09-pkg"
        (package / "code" / "mind2act_eval").mkdir(parents=True)
        rows = []
        layouts = {}
        for difficulty in ("medium", "hard"):
            spec_rel = f"train/CP09/specs/{difficulty}/seed003.json"
            layout_path = package / spec_rel
            layout_path.parent.mkdir(parents=True)
            layout_path.write_text(json.dumps({
                "task_id": "CP09",
                "instance_id": "seed003",
                "difficulty": difficulty,
                "config": {},
            }))
            layouts[difficulty] = layout_path
            rows.append({
                "task": "CP09",
                "difficulty": difficulty,
                "split": "train",
                "instance_id": "seed003",
                "spec": spec_rel,
                "asset_root": "train/CP09",
            })
        (package / "INSTANCE-MAP.json").write_text(json.dumps(rows))
        with (
            mock.patch.object(make_task, "ROOT", self.folder),
            mock.patch.object(make_task.shutil, "which", return_value=None),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(make_task.main(["--layout", str(layouts["medium"])]), 0)
            self.assertEqual(make_task.main(["--layout", str(layouts["hard"])]), 0)
        med_dir = self.folder / "tasks" / "CP09_medium_seed003"
        hard_dir = self.folder / "tasks" / "CP09_hard_seed003"
        self.assertTrue(med_dir.is_dir())
        self.assertTrue(hard_dir.is_dir())
        med_compose = (med_dir / "environment" / "docker-compose.yaml").read_text()
        hard_compose = (hard_dir / "environment" / "docker-compose.yaml").read_text()
        self.assertIn("M2A_SPEC: /data/train/CP09/specs/medium/seed003.json", med_compose)
        self.assertIn("M2A_SPEC: /data/train/CP09/specs/hard/seed003.json", hard_compose)
        self.assertIn("M2A_CACHE_ROOT: ${M2A_CACHE_ROOT:-}", med_compose)
        self.assertIn("GET /spec", (med_dir / "instruction.md").read_text().splitlines()[0])

    def test_mini_world_clean_and_random_pairs_generate_distinct_task_dirs_from_scenes_json(self):
        package = self.folder / "mini-assets"
        (package / "code" / "mind2act_eval").mkdir(parents=True)
        rows = []
        layouts = {}
        pairs = [
            ("M1", "easy", "M_easy_0afeff50be06b450"),
            ("PR1", "medium", "PR1_medium_04b867fb0d33c0b3"),
        ]
        for task_id, diff, iid in pairs:
            for mode in ("clean", "random"):
                spec_rel = f"specs/{task_id}/{diff}/{mode}/{iid}.json"
                layout_path = package / spec_rel
                layout_path.parent.mkdir(parents=True, exist_ok=True)
                layout_path.write_text(json.dumps({
                    "task_id": task_id,
                    "instance_id": iid,
                    "difficulty": diff,
                    "variation": {"mode": mode},
                    "config": {"layout_split": "mini", "instruction": f"{task_id} {mode}"},
                }))
                layouts[(task_id, mode)] = layout_path
                rows.append({
                    "task_id": task_id,
                    "difficulty": diff,
                    "instance_id": iid,
                    "split": "mini",
                    "mode": mode,
                    "spec": spec_rel,
                    "asset_root": ".",
                    "variation_manifest": f"variation-{task_id}.json" if mode == "random" else None,
                })
        (package / "SCENES.json").write_text(json.dumps(rows))
        with (
            mock.patch.object(make_task, "ROOT", self.folder),
            mock.patch.object(make_task.shutil, "which", return_value=None),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for layout_path in layouts.values():
                self.assertEqual(make_task.main(["--layout", str(layout_path)]), 0)
        expected_dirs = {
            "clean_M1_easy_M_easy_0afeff50be06b450",
            "random_M1_easy_M_easy_0afeff50be06b450",
            "clean_PR1_medium_04b867fb0d33c0b3",
            "random_PR1_medium_04b867fb0d33c0b3",
        }
        actual_dirs = {path.name for path in (self.folder / "tasks").iterdir() if path.is_dir()}
        self.assertEqual(actual_dirs, expected_dirs)
        rand_compose = (self.folder / "tasks" / "random_PR1_medium_04b867fb0d33c0b3" / "environment" / "docker-compose.yaml").read_text()
        self.assertIn("M2A_SPEC: /data/specs/PR1/medium/random/PR1_medium_04b867fb0d33c0b3.json\n", rand_compose)
        self.assertIn("M2A_ASSET_ROOT: /data\n", rand_compose)


class MakePackageTest(unittest.TestCase):
    """A small stand-in for the released assets: two archives, their checksums and the instance map."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.release = self.folder / "release"
        (self.release / "archives").mkdir(parents=True)
        self.rows = [self.archive("validation-PR5-01.tar.zst", "validation/PR5/payload", "VAL_PR5_easy_001"),
                     self.archive("train-PR5-01.tar.zst", "train/PR5/b", "PR5-easy-train-002")]
        self.write_index()
        self.wheel = self.folder / "mind2act_dev-9.9.9-py3-none-any.whl"
        with zipfile.ZipFile(self.wheel, "w") as wheel:
            wheel.writestr("mind2act_eval/__init__.py", "")
            wheel.writestr("mind2act_dev-9.9.9.dist-info/METADATA", "")
        self.out = self.folder / "package"

    def archive(self, name, root, instance, assets=("scene.usda",)):
        stage = self.folder / "stage" / name
        shutil.rmtree(stage, ignore_errors=True)
        layout = stage / root / "specs" / "easy" / f"{instance}.json"
        layout.parent.mkdir(parents=True)
        layout.write_text(json.dumps({**LAYOUT, "instance_id": instance, "assets": {"station": "scene.usda"}}))
        for asset in assets:
            (stage / root / asset).write_text("usd")
        subprocess.run(["tar", "--zstd", "-cf", str(self.release / "archives" / name), "-C", str(stage), "."], check=True)
        return {"archive": name, "asset_root": root, "instance_id": instance, "task": "PR5", "difficulty": "easy",
                "split": name.split("-")[0], "spec": f"{root}/specs/easy/{instance}.json",
                "spec_file_sha256": make_package.sha256(layout)}

    def write_index(self):
        index = self.release / "INSTANCE-MAP.json"
        index.write_text(json.dumps(self.rows))
        names = [index, *sorted((self.release / "archives").iterdir())]
        (self.release / "SHA256SUMS").write_text("".join(
            f"{make_package.sha256(path)}  {path.relative_to(self.release).as_posix()}\n" for path in names))

    def make(self, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return make_package.main(["--release", str(self.release), "--wheel", str(self.wheel),
                                      "--out", str(self.out), "--task", "PR5", *extra])

    def held(self):
        return [row["instance_id"] for row in json.loads((self.out / "INSTANCE-MAP.json").read_text())]

    def test_a_split_is_unpacked_with_the_code_and_tasks_are_made_from_it(self):
        self.assertEqual(self.make("--split", "validation"), 0)
        self.assertEqual(self.held(), ["VAL_PR5_easy_001"])
        self.assertTrue((self.out / "code" / "mind2act_eval" / "__init__.py").is_file())
        self.assertFalse((self.out / "code" / "mind2act_dev-9.9.9.dist-info").exists())
        task = self.folder / "task"
        with contextlib.redirect_stdout(io.StringIO()):
            make_task.main(["--layout", str(self.out / self.rows[0]["spec"]), "--out", str(task)])
        self.assertIn("M2A_ASSET_ROOT: /data/validation/PR5/payload\n",
                      (task / "environment" / "docker-compose.yaml").read_text())
        self.assertEqual(self.make("--split", "train"), 0)
        self.assertEqual(self.held(), ["PR5-easy-train-002", "VAL_PR5_easy_001"])

    def test_nothing_is_written_for_a_missing_or_altered_archive(self):
        (self.release / "archives" / "train-PR5-01.tar.zst").unlink()
        with self.assertRaisesRegex(SystemExit, "train-PR5-01.tar.zst"):
            self.make()
        (self.release / "archives" / "validation-PR5-01.tar.zst").write_bytes(b"altered")
        with self.assertRaisesRegex(SystemExit, "does not match SHA256SUMS"):
            self.make("--split", "validation")
        self.assertFalse(self.out.exists())

    def test_an_altered_instance_map_is_refused(self):
        (self.release / "INSTANCE-MAP.json").write_text("[]")
        with self.assertRaisesRegex(SystemExit, "INSTANCE-MAP.json does not match"):
            self.make()

    def test_a_layout_whose_asset_is_missing_is_reported_and_not_listed(self):
        self.rows[0] = self.archive("validation-PR5-01.tar.zst", "validation/PR5/payload", "VAL_PR5_easy_001",
                                    assets=())
        self.write_index()
        self.assertEqual(self.make("--split", "validation"), 1)
        self.assertFalse((self.out / "INSTANCE-MAP.json").exists())

    def test_duplicate_bare_instance_ids_across_difficulties_are_both_preserved(self):
        self.rows = [
            {
                **self.archive("train-CP09-medium.tar.zst", "train/CP09/m", "seed000"),
                "task": "CP09",
                "difficulty": "medium",
                "split": "train",
            },
            {
                **self.archive("train-CP09-hard.tar.zst", "train/CP09/h", "seed000"),
                "task": "CP09",
                "difficulty": "hard",
                "split": "train",
            },
        ]
        self.write_index()
        with contextlib.redirect_stdout(io.StringIO()):
            code = make_package.main(["--release", str(self.release), "--wheel", str(self.wheel),
                                      "--out", str(self.out), "--task", "CP09"])
        self.assertEqual(code, 0)
        saved = json.loads((self.out / "INSTANCE-MAP.json").read_text())
        self.assertEqual(len(saved), 2)
        self.assertEqual({row["difficulty"] for row in saved}, {"medium", "hard"})

    def test_tar_gz_archive_is_unpacked_by_suffix(self):
        stage = self.folder / "stage" / "train-CP09-gz"
        root = "train/CP09/gz"
        layout = stage / root / "specs" / "easy" / "seed003.json"
        layout.parent.mkdir(parents=True)
        layout.write_text(json.dumps({**LAYOUT, "task_id": "CP09", "instance_id": "seed003",
                                      "assets": {"station": "scene.usda"}}))
        (stage / root / "scene.usda").write_text("usd")
        archive_name = "train-CP09-01.tar.gz"
        subprocess.run(["tar", "-czf", str(self.release / "archives" / archive_name), "-C", str(stage), "."],
                       check=True)
        self.rows = [{
            "archive": archive_name,
            "asset_root": root,
            "instance_id": "seed003",
            "task": "CP09",
            "difficulty": "easy",
            "split": "train",
            "spec": f"{root}/specs/easy/seed003.json",
            "spec_file_sha256": make_package.sha256(layout),
        }]
        self.write_index()
        with contextlib.redirect_stdout(io.StringIO()):
            code = make_package.main(["--release", str(self.release), "--wheel", str(self.wheel),
                                      "--out", str(self.out), "--task", "CP09"])
        self.assertEqual(code, 0)
        self.assertTrue((self.out / root / "scene.usda").is_file())
        self.assertEqual(self.held(), ["seed003"])

    def test_mini_world_scenes_json_unpacks_shared_common_and_task_archives(self):
        mini_release = self.folder / "mini-release"
        (mini_release / "archives").mkdir(parents=True)
        shared_stage = self.folder / "stage" / "shared-common"
        (shared_stage / "shared" / "robots" / "x5").mkdir(parents=True)
        (shared_stage / "shared" / "robots" / "x5" / "x5.usda").write_text("usd")
        subprocess.run(
            ["tar", "--zstd", "-cf", str(mini_release / "archives" / "shared-common.tar.zst"), "-C", str(shared_stage), "."],
            check=True,
        )
        task_stage = self.folder / "stage" / "mini-PR1"
        task_stage.mkdir(parents=True)
        (task_stage / "variation-PR1.json").write_text("{}")
        (task_stage / "pr1_scene.usda").write_text("usd")
        scenes = []
        iid = "PR1_medium_04b867fb0d33c0b3"
        for mode in ("clean", "random"):
            spec_rel = f"specs/PR1/medium/{mode}/{iid}.json"
            spec_path = task_stage / spec_rel
            spec_path.parent.mkdir(parents=True, exist_ok=True)
            spec_path.write_text(json.dumps({
                "task_id": "PR1",
                "instance_id": iid,
                "difficulty": "medium",
                "variation": {"mode": mode},
                "assets": {"x5": "shared/robots/x5/x5.usda", "station": "pr1_scene.usda"},
                "config": {"layout_split": "mini", "instruction": "Adjust slider."},
            }))
            scenes.append({
                "task_id": "PR1",
                "difficulty": "medium",
                "instance_id": iid,
                "split": "mini",
                "mode": mode,
                "pair_index": 0,
                "seed": 12345,
                "spec": spec_rel,
                "asset_root": ".",
                "variation_manifest": "variation-PR1.json" if mode == "random" else None,
            })
        subprocess.run(
            ["tar", "--zstd", "-cf", str(mini_release / "archives" / "mini-PR1.tar.zst"), "-C", str(task_stage), "."],
            check=True,
        )
        scenes_path = mini_release / "SCENES.json"
        scenes_path.write_text(json.dumps(scenes))
        entries = [scenes_path, *sorted((mini_release / "archives").iterdir())]
        (mini_release / "SHA256SUMS").write_text("".join(
            f"{make_package.sha256(path)}  {path.relative_to(mini_release).as_posix()}\n" for path in entries
        ))
        mini_out = self.folder / "mini-pkg"
        with contextlib.redirect_stdout(io.StringIO()):
            code = make_package.main([
                "--release", str(mini_release), "--wheel", str(self.wheel),
                "--out", str(mini_out), "--task", "PR1", "--mode", "random",
            ])
        self.assertEqual(code, 0)
        saved = json.loads((mini_out / "INSTANCE-MAP.json").read_text())
        self.assertEqual([(row["mode"], row["instance_id"]) for row in saved], [("random", iid)])
        self.assertTrue((mini_out / "variation-PR1.json").is_file())
        self.assertTrue((mini_out / "shared" / "robots" / "x5" / "x5.usda").is_file())
        with contextlib.redirect_stdout(io.StringIO()):
            code = make_package.main([
                "--release", str(mini_release), "--wheel", str(self.wheel),
                "--out", str(mini_out), "--task", "PR1", "--mode", "clean",
            ])
        self.assertEqual(code, 0)
        saved = json.loads((mini_out / "INSTANCE-MAP.json").read_text())
        self.assertEqual([(row["mode"], row["instance_id"]) for row in saved], [("clean", iid), ("random", iid)])


class HostComposeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        self.lib = folder / "lib"
        self.lib.mkdir()
        for name in ("libcuda.so.1", "libnvidia-ml.so.580", "libEGL_nvidia.so.0", "unrelated.so"):
            (self.lib / name).touch()
        (self.lib / "libnvidia-dir").mkdir()
        self.smi = folder / "nvidia-smi"
        self.smi.touch()
        self.package = folder / "pr5"
        (self.package / "code" / "mind2act_eval").mkdir(parents=True)
        (self.package / "scene").mkdir()
        real_exists = os.path.exists
        self.patches = [mock.patch.object(make_host_compose, "LIBDIR", str(self.lib)),
                        mock.patch.object(make_host_compose, "OTHER_FILES", (str(self.smi),)),
                        mock.patch.object(make_host_compose.os.path, "exists",
                                          lambda path: path.startswith("/dev/nvidia") or real_exists(path))]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_the_gpu_the_driver_files_and_the_package_read_only(self):
        text = make_host_compose.compose(5, self.package)
        self.assertIn('      - "/dev/nvidia5:/dev/nvidia5"', text)
        volumes = re.findall(r'^      - "(\S+?):(\S+?):ro"$', text, re.M)
        self.assertEqual({source for source, _ in volumes},
                         {str(self.lib / name) for name in ("libcuda.so.1", "libnvidia-ml.so.580", "libEGL_nvidia.so.0")}
                         | {str(self.smi), str(self.package)})
        self.assertIn((str(self.package), "/data"), volumes)
        self.assertEqual(len(re.findall(r"^      - ", text, re.M)), 4 + len(volumes))

    def test_nvidia_runtime_uses_toolkit_reservation(self):
        text = make_host_compose.compose(2, self.package, nvidia_runtime=True)
        self.assertIn('device_ids: ["2"]', text)
        self.assertIn("driver: nvidia", text)
        self.assertIn(f'"{self.package}:/data:ro"', text)
        self.assertNotIn("/dev/nvidia", text)

    def test_cache_root_adds_cache_mount_and_env(self):
        cache_dir = (self.package.parent / "cache").resolve()
        cache_dir.mkdir()
        for nvidia_runtime in (False, True):
            text = make_host_compose.compose(2, self.package, nvidia_runtime=nvidia_runtime, cache_root=cache_dir)
            self.assertIn(f'      - "{cache_dir}:/cache"', text)
            self.assertIn("    environment:\n      M2A_CACHE_ROOT: /cache", text)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = make_host_compose.main([
                "--gpu", "2", "--package", str(self.package), "--nvidia-runtime", "--cache-root", str(cache_dir),
            ])
        self.assertEqual(code, 0)
        self.assertIn(f'      - "{cache_dir}:/cache"', buf.getvalue())
        self.assertIn("      M2A_CACHE_ROOT: /cache", buf.getvalue())

    def test_the_simulator_reads_code_and_assets_from_the_mount(self):
        self.assertIn("ENV PYTHONPATH=/data/code:/opt/m2a", (SIMULATOR / "Dockerfile").read_text())
        self.assertIn('\\"asset_root\\": \\"$M2A_ASSET_ROOT\\"', (SIMULATOR / "run.sh").read_text())
        self.assertIn("M2A_ASSET_ROOT: {{ASSET_ROOT}}", (TEMPLATE / "environment" / "docker-compose.yaml").read_text())
        for path in (SIMULATOR / "Dockerfile", SIMULATOR / "run.sh", TEMPLATE / "environment" / "docker-compose.yaml"):
            self.assertNotIn("/pr5", path.read_text(), path)

    def test_a_gpu_without_a_package_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            make_host_compose.main(["--gpu", "0"])
        self.assertEqual(raised.exception.code, 2)

    def test_a_directory_that_is_not_the_data_package_is_refused(self):
        shutil.rmtree(self.package / "scene")
        with self.assertRaisesRegex(SystemExit, "not a data package"):
            make_host_compose.compose(0, self.package)
        (self.package / "INSTANCE-MAP.json").write_text("[]")
        self.assertIn(f'"{self.package}:/data:ro"', make_host_compose.compose(0, self.package))

    def test_compare_reports_binds_this_host_lacks(self):
        script = self.lib.parent / "launch.sh"
        script.write_text(f"{self.lib}/libcuda.so.1:{self.lib}/libcuda.so.1:ro\n"
                          f"{self.lib}/libnvidia-gone.so:{self.lib}/libnvidia-gone.so:ro\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(make_host_compose.compare(script), 1)
        script.write_text(f"{self.lib}/libcuda.so.1:{self.lib}/libcuda.so.1:ro\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(make_host_compose.compare(script), 0)


class BaseImageTest(unittest.TestCase):
    """What the base image may add to Isaac Sim, and which base the simulator image starts from, read from the files."""

    def test_the_simulator_image_starts_from_a_base_that_can_be_swapped(self):
        self.assertEqual((SIMULATOR / "Dockerfile").read_text().splitlines()[:2],
                         ["ARG BASE_IMAGE=m2a-base:latest", "FROM ${BASE_IMAGE}"])
        build_script = (ROOT / "docker" / "build.sh").read_text()
        for tag in ("m2a-base", "m2a-sim", "m2a-client"):
            self.assertIn(f'tag="${{1:-{tag}:latest}}"', build_script, tag)

    def test_the_base_adds_pinned_packages_to_the_official_isaac_sim(self):
        dockerfile = (SIMULATOR / "Dockerfile.base").read_text()
        self.assertEqual(dockerfile.splitlines()[0], "FROM nvcr.io/nvidia/isaac-sim:5.1.0")
        self.assertNotIn("curobo", dockerfile.lower())
        pip = [run.replace("\\\n", " ") for run in re.findall(r"^RUN ((?:.*\\\n)*.*)$", dockerfile, re.M) if "pip install" in run]
        self.assertEqual(len(pip), 1)
        self.assertIn("pip install --no-cache-dir --no-deps --require-hashes ", pip[0])
        requirements = [line.split() for line in (SIMULATOR / "base-requirements.txt").read_text().splitlines()]
        self.assertEqual({requirement.split("==")[0] for requirement, _ in requirements}, {"shapely", "h5py"})
        for requirement, option in requirements:
            self.assertRegex(requirement, r"^[\w.-]+==\d[\w.]*$")
            self.assertRegex(option, r"^--hash=sha256:[0-9a-f]{64}$", requirement)
        sim_dockerfile = (SIMULATOR / "Dockerfile").read_text()
        self.assertIn("COPY --chown=1234:1234 m2a_server/ /opt/m2a/m2a_server/", sim_dockerfile)
        self.assertIn("docker/sim/launch_with_cache.py", sim_dockerfile)
        self.assertIn("EXPOSE 8765", sim_dockerfile)
        self.assertIn('CMD ["/opt/m2a/bin/run.sh"]', sim_dockerfile)
        self.assertNotIn("parallel_eval", sim_dockerfile)


class CacheBridgeTest(unittest.TestCase):
    """Exercise docker/sim/launch_with_cache.py against mind2act_eval.episode_storage."""

    def test_launch_with_cache_sets_inheritable_lock_fd_and_env(self):
        launcher = SIMULATOR / "launch_with_cache.py"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            output = root / "runs"
            cache_root = root / "cache"
            output.mkdir()
            cache_root.mkdir()
            probe = (
                "import json, os\n"
                "from mind2act_eval.episode_storage import worker_cache\n"
                "wc = worker_cache()\n"
                "print(json.dumps({\n"
                "    'worker_cache': str(wc) if wc is not None else None,\n"
                "    'node_cache': os.environ.get('MIND2ACT_EVAL_NODE_CACHE'),\n"
                "    'lock_fd': os.environ.get('MIND2ACT_EVAL_CACHE_LOCK_FD'),\n"
                "    'cuda_cache': os.environ.get('CUDA_CACHE_PATH'),\n"
                "}))\n"
            )
            env = {**os.environ, "M2A_CACHE_ROOT": str(cache_root)}
            done = subprocess.run(
                [sys.executable, str(launcher), str(output), "--", sys.executable, "-c", probe],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            info = json.loads(done.stdout)
            self.assertIsNotNone(info["worker_cache"])
            self.assertEqual(info["worker_cache"], info["node_cache"])
            self.assertTrue(info["lock_fd"].isdigit())
            self.assertEqual(info["cuda_cache"], str(Path(info["node_cache"]) / "cuda"))
            self.assertTrue((Path(info["node_cache"]) / "active.lock").is_file())

            env_no_cache = {k: v for k, v in os.environ.items() if k not in (
                "M2A_CACHE_ROOT", "MIND2ACT_EVAL_NODE_CACHE", "MIND2ACT_EVAL_CACHE_LOCK_FD", "CUDA_CACHE_PATH",
            )}
            done_plain = subprocess.run(
                [sys.executable, str(launcher), str(output), "--", sys.executable, "-c", probe],
                env=env_no_cache, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(done_plain.returncode, 0, done_plain.stderr)
            plain = json.loads(done_plain.stdout)
            self.assertIsNone(plain["worker_cache"])
            self.assertIsNone(plain["node_cache"])


class TemplateIsolationTest(unittest.TestCase):
    """What leak-check.sh confirms on a running task, read from the template instead."""

    def test_the_agents_image_gets_only_claude_and_devices(self):
        dockerfile = (CLIENT / "Dockerfile").read_text()
        copies = re.findall(r"^(?:COPY|ADD)\s+(.+)$", dockerfile, re.M)
        self.assertRegex(copies[0], r"^--from=claude-code \S+/claude\.exe /usr/local/bin/claude$")
        self.assertIn("RUN npm install -g @anthropic-ai/claude-code@", dockerfile)
        self.assertEqual(copies[1:], ["m2a_server/devices/ /opt/devices/"])
        self.assertEqual(sorted(path.name for path in (TEMPLATE / "environment").iterdir()), ["docker-compose.yaml"])
        self.assertIn('docker_image = "{{CLIENT_IMAGE}}"', toml_section((TEMPLATE / "task.toml").read_text(), "environment"))

    def test_compose_configures_the_simulator_only(self):
        compose = (TEMPLATE / "environment" / "docker-compose.yaml").read_text()
        self.assertEqual(re.findall(r"^  (\S+):$", compose, re.M), ["simulator"])
        self.assertIn("    networks: [default]", compose)
        self.assertNotIn("volumes", compose)

    def test_the_agent_sees_only_the_device_url_and_token(self):
        task = (TEMPLATE / "task.toml").read_text()
        names = re.findall(r"^(\w+) =", toml_section(task, "environment.env"), re.M)
        self.assertEqual(names, ["ROBOT_DEVICE_URL", "M2A_TOKEN"])
        instruction = (TEMPLATE / "instruction.md").read_text()
        self.assertTrue(instruction.startswith("Task: {{INSTRUCTION}}\n"))
        for expected in ("/opt/devices/README.txt", "device_sdk", "python3 -m device_sdk", "get_spec()", "no environment reset"):
            self.assertIn(expected, instruction)
        for forbidden in ("/runs", "/data/", "outcome.json", "mind2act_eval"):
            self.assertNotIn(forbidden, instruction)

    def test_the_verifier_runs_apart_on_what_the_simulator_left(self):
        task = (TEMPLATE / "task.toml").read_text()
        self.assertIn('environment_mode = "separate"', toml_section(task, "verifier"))
        self.assertIn('service = "simulator"', toml_section(task, "[verifier.collect]"))
        artifacts = toml_section(task, "[artifacts]")
        self.assertIn('source = "/runs"', artifacts)
        self.assertIn('service = "simulator"', artifacts)
        tests_dockerfile = (TEMPLATE / "tests" / "Dockerfile").read_text()
        self.assertEqual(re.findall(r"^COPY\s+(.+)$", tests_dockerfile, re.M), ["test.sh grade.py /tests/"])


if __name__ == "__main__":
    unittest.main()
