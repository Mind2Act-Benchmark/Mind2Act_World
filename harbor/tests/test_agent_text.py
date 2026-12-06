"""The texts the agent is given besides the formats, rendered from the official package for a station.

tests/fixtures/agent_text/PR5/ holds what the GPU machine checked on 2026-12-02 against the official
texts for the PR5 station. The robot manual there was rewrapped, so
it is compared without regard to line breaks.
"""
import math
import unittest
from unittest import mock

from support import ROOT, Running

from m2a_server import agent_text
from m2a_server.backends import fake
from m2a_server.motion import EefMotion

VERIFIED = ROOT / "tests" / "fixtures" / "agent_text" / "PR5"
HALF = math.sqrt(0.5)
PR5_MOUNTS = {"left": [-0.3, -0.45, 0.765, HALF, 0., 0., HALF], "right": [0.3, -0.45, 0.765, HALF, 0., 0., HALF]}


def pr5_texts():
    motion = EefMotion({arm: tuple(mount[:3]) for arm, mount in PR5_MOUNTS.items()})
    return agent_text.render(motion.bounds, motion.max_duration_s, PR5_MOUNTS, 0.768)


def verified(name):
    return (VERIFIED / name).read_text().rstrip("\n")


def words(text):
    return " ".join(text.split())


class RenderTest(unittest.TestCase):
    def test_the_pr5_station_gets_the_texts_checked_on_the_gpu_machine(self):
        texts = pr5_texts()
        self.assertEqual(words(texts["robot_manual"]), words(verified("robot.md")))
        self.assertEqual(texts["move_eef"], verified("move_eef.md"))
        self.assertEqual(texts["wait"], verified("wait_steps.md"))
        for absent in ("memory_resolve", "give_up", "150 LLM"):
            self.assertNotIn(absent, texts["robot_manual"])

    def test_the_manual_follows_the_station(self):
        moved = {arm: [mount[0], mount[1] + 0.1, *mount[2:]] for arm, mount in PR5_MOUNTS.items()}
        motion = EefMotion({arm: tuple(mount[:3]) for arm, mount in moved.items()})
        texts = agent_text.render(motion.bounds, motion.max_duration_s, moved, 0.8)
        self.assertIn("(-0.300, -0.350, 0.765)", texts["robot_manual"])
        self.assertIn("0.800", texts["robot_manual"])
        self.assertIn("left_y=[-1.15, 0.45]", texts["move_eef"])

    def test_a_rewritten_official_manual_is_refused(self):
        from mind2act_eval.adapters.agent_input import templates
        original = templates.render_system
        for old, _ in agent_text.OMITTED:
            with self.subTest(sentence=old[:30]):
                def rewritten(profile, old=old):
                    return original(profile).replace(old.split()[0] + " ", "Some ", 1)
                with mock.patch.object(templates, "render_system", rewritten), \
                        self.assertRaisesRegex(ValueError, "OMITTED"):
                    pr5_texts()

    def test_a_different_wait_range_is_refused(self):
        motion = EefMotion({arm: tuple(mount[:3]) for arm, mount in PR5_MOUNTS.items()})
        with self.assertRaisesRegex(ValueError, "wait range"):
            agent_text.render(motion.bounds, motion.max_duration_s, PR5_MOUNTS, 0.768, wait_ticks=(1, 600))

    def test_recipes_come_from_the_official_package(self):
        for difficulty in ("easy", "medium", "hard"):
            with self.subTest(difficulty=difficulty):
                self.assertEqual(agent_text.recipe("PR5", difficulty), verified(f"PR5-{difficulty}.md"))
        self.assertTrue(agent_text.recipe("CP01", "easy").startswith("# "))
        self.assertIsNone(agent_text.recipe("PR5", "unknown"))
        self.assertIsNone(agent_text.recipe("XX9", "easy"))
        self.assertIsNone(agent_text.recipe(None, None))


class SpecTest(unittest.TestCase):
    def test_the_spec_carries_the_planners_texts(self):
        texts = pr5_texts()
        with mock.patch.object(fake.FakeBackend.planner, "texts", texts), Running() as server:
            spec = server.http("GET", "/v1/spec")[1]
        self.assertEqual(spec["robot_manual"], texts["robot_manual"])
        self.assertEqual(spec["actions"]["move_eef"]["meaning"], texts["move_eef"])
        self.assertEqual(spec["actions"]["wait"]["meaning"], texts["wait"])
        self.assertIsNone(spec["task_recipe"])
        self.assertTrue(any("wait_steps is `m2a wait <ticks>`" in note for note in spec["notes"]), spec["notes"])

    def test_without_a_station_the_spec_has_no_manual(self):
        with Running() as server:
            spec = server.http("GET", "/v1/spec")[1]
        self.assertIsNone(spec["robot_manual"])
        self.assertIn("120 ticks are one simulated second", spec["actions"]["wait"]["meaning"])


if __name__ == "__main__":
    unittest.main()
