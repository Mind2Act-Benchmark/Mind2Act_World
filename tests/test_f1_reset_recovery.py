import pytest

from mind2act_eval.contracts import NativeEvidence
from mind2act_eval.tasks.F1.evidence import measure_row
from mind2act_eval.tasks.F1.instances import layout
from mind2act_eval.tasks.F1.judge import Judge
from mind2act_eval.tasks.F1.mechanism import Slider, Timeline
from mind2act_eval.tasks.F1.scorer import score


class LineRail:
    def __init__(self):
        self.case = {
            "space": {"kind": "line", "positions": 5},
            "buttons": ["A", "B"],
            "mapping": {"A": "left", "B": "right"},
            "layout": {"slider_center_xy": [0.0, 0.0], "slider_size_xy": [0.4, 0.05]},
            "execution": {"start": 0, "target": 2},
            "timing": {"button_feedback_seconds": 0.05, "hold_seconds": 0.05},
        }
        self.protocol = {"press_threshold_m": 0.003, "release_threshold_m": 0.001}
        lay = layout()
        self.slider = Slider(self.case, lay, self.protocol["press_threshold_m"],
                             self.protocol["release_threshold_m"])
        self.timeline = Timeline(self.slider, lay, round(self.case["timing"]["hold_seconds"] * 120))
        self.judge = Judge(self.case, self.protocol, lay)
        self.rows = []
        self.goal_visible = False

    def show_goal(self):
        self.goal_visible = True

    def step(self, pressed=None):
        tick = len(self.rows) + 1
        depths = {b: 0.004 if b == pressed else 0.0 for b in self.case["buttons"]}
        contacts = {b: b == pressed for b in depths}
        arm_pairs = {b: {"Left": [], "Right": []} for b in depths}
        events, failures = self.slider.update(tick, depths, contacts, arm_pairs)
        row = measure_row(tick, self.slider.stage, [0.0] * 12, self.slider,
                          depths, contacts, self.goal_visible, events, failures)
        grade = self.judge.sample(row)
        self.rows.append(row)
        released = all(d < self.protocol["release_threshold_m"] for d in depths.values())
        self.timeline.advance(tick, self.slider.ready_to_reset(released), self.show_goal,
                              released=released)
        return grade

    def score(self):
        evidence = NativeEvidence("F1", "synthetic-line", len(self.rows),
                                  {"case": self.case, "protocol": self.protocol, "rows": self.rows})
        return score(evidence)

    def assert_shortest_route_scores_full_credit(self):
        for _ in range(2):
            self.step("B")
            for _ in range(self.slider.feedback_ticks):
                grade = self.step()
        assert grade["task_success"]
        assert grade["execution_presses"] == grade["shortest_presses"] == 2
        assert grade["protocol_violations"] == []
        result = self.score()
        assert result.value == 100.0
        assert not result.components["protocol_violations"]


@pytest.fixture
def resetting_rail():
    rail = LineRail()
    for button in ("A", "B"):
        rail.step(button)
        for _ in range(rail.slider.feedback_ticks - 1):
            rail.step()
    assert rail.slider.stage == "reset"
    assert not rail.slider.motion_complete()
    assert not rail.goal_visible
    return rail


def test_reset_recovers_after_one_interrupted_move(resetting_rail):
    rail = resetting_rail
    start = rail.case["execution"]["start"]
    rail.step("B")
    assert rail.slider.pos != start
    assert rail.slider.stage == "reset"
    for _ in range(rail.slider.feedback_ticks - 1):
        rail.step()
    assert rail.rows[-1]["slider_motion_complete"]
    assert rail.rows[-1]["pos"] != start
    assert rail.slider.pos == start
    assert rail.slider.stage == "reset"
    assert not rail.goal_visible

    for _ in range(rail.slider.feedback_ticks):
        rail.step()
    assert rail.slider.pos == start
    assert rail.slider.motion_complete()
    assert rail.slider.stage == "execution"
    assert rail.goal_visible
    rail.assert_shortest_route_scores_full_credit()


def test_reset_waits_for_button_release_at_start(resetting_rail):
    rail = resetting_rail
    # Press against the left boundary so the logical start stays the same.
    for _ in range(rail.slider.feedback_ticks):
        rail.step("A")
    assert rail.slider.pos == rail.case["execution"]["start"]
    assert rail.slider.motion_complete()
    assert rail.slider.stage == "reset"
    assert not rail.goal_visible

    rail.step()
    assert rail.slider.stage == "execution"
    assert rail.goal_visible
    assert rail.step()["protocol_violations"] == []
    rail.assert_shortest_route_scores_full_credit()


def test_reset_stays_hidden_while_buttons_are_pressed_continuously(resetting_rail):
    rail = resetting_rail
    for _ in range(2 * rail.slider.feedback_ticks):
        for button in ("B", "A"):
            grade = rail.step(button)
            assert rail.rows[-1]["events"]
            assert not rail.slider.motion_complete()
            assert rail.slider.stage == "reset"
            assert not rail.goal_visible
    assert not grade["prerequisites"]
    assert grade["execution_presses"] == 0
    assert rail.score().value == 0.0
