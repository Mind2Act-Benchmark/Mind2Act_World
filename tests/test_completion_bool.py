from types import SimpleNamespace

import numpy as np
import pytest

from mind2act_eval.runner.completion import completed
from mind2act_eval.tasks.CP01.scene import CP01Scene
from mind2act_eval.tasks.CP02.scene import CP02Scene
from mind2act_eval.tasks.CP03.scene import CP03Scene
from mind2act_eval.tasks.CP04.scene import CookingScene
from mind2act_eval.tasks.CP08.scene import StructureScene
from mind2act_eval.tasks.CP09.scene import RestorationScene
from mind2act_eval.tasks.PR1.scene import RheostatScene
from mind2act_eval.tasks.PR2.scene import VoltageScene


@pytest.fixture(params=[("CP01", "is_success"), ("CP04", "events_complete")])
def completion_probe(request):
    return request.param


@pytest.mark.parametrize(
    "ready, expected", [(True, True), (False, False), (np.bool_(True), True), (np.bool_(False), False)]
)
def test_completed_normalizes_boolean_scalars(completion_probe, ready, expected):
    task_id, name = completion_probe
    scene = SimpleNamespace(**{name: lambda: ready})

    assert completed(scene, task_id) is expected


@pytest.mark.parametrize(
    "ready", [0, 1, np.int64(0), np.int64(1), 1.0, None, "true", [], {}, np.array(True)]
)
def test_completed_rejects_non_boolean_values(completion_probe, ready):
    task_id, name = completion_probe
    scene = SimpleNamespace(**{name: lambda: ready})

    with pytest.raises(TypeError, match=rf"^{task_id} {name}\(\) must return bool$"):
        completed(scene, task_id)


@pytest.fixture(params=[
    pytest.param(((0, 0), 1, 0, False, None, False), id="no-drop"),
    pytest.param(((-1, 0), 1, 0, False, 1, True), id="ceiling-reached"),
    pytest.param(((-1, 0), 0, 0, False, 1, False), id="below-ceiling"),
    pytest.param(((-1, 0), 1, 1, False, 1, False), id="extra-item"),
    pytest.param(((-1, -1), 0, 0, False, 0, False), id="all-dropped"),
    pytest.param(((0, 0), 2, 0, True, None, True), id="full-success"),
])
def placement_state(request):
    heights, credit, wrong, full, ceiling, success = request.param
    return SimpleNamespace(
        bodies=[
            {"position": (0.0, 0.0, np.float64(z)), "touch_robot": False}
            for z in heights
        ],
        credit=np.int64(credit),
        wrong=np.int64(wrong),
        full=full,
        ceiling=ceiling,
        success=success,
    )


def assert_placement_completion(scene, task_id, state):
    ceiling = scene._credit_ceiling()
    if state.ceiling is None:
        assert ceiling is None
    else:
        assert type(ceiling) is int
        assert ceiling == state.ceiling
    assert scene.is_complete() is state.full
    assert scene.is_success() is state.success
    assert completed(scene, task_id) is state.success


def test_cp01_completion(placement_state):
    state = placement_state
    scene = CP01Scene.__new__(CP01Scene)
    tray_position = (0.0, 0.0, np.float64(0))
    scene._setup = {
        "tray_initial_positions_m": [tray_position],
        "items": [{"kind": "food"}, {"kind": "food"}],
        "orders": [["food", "food"]],
    }
    scene._grade = {
        "task_success": np.bool_(state.full),
        "credited_foods": state.credit,
        "wrong_or_extra_items": state.wrong,
        "terminal_measurements": {"bodies": [*state.bodies, {"position": tray_position}]},
    }

    assert_placement_completion(scene, "CP01", state)


def test_cp02_completion(placement_state):
    state = placement_state
    scene = CP02Scene.__new__(CP02Scene)
    scene._task = SimpleNamespace(
        latest={"bodies": state.bodies},
        spec={"assembly_z_m": 0.0},
        grade=lambda: {
            "physical_task_success": np.bool_(state.full),
            "task_process_pass": np.bool_(state.full),
            "credited_macarons": state.credit,
            "core_wrong_or_extra_items": state.wrong,
        },
    )

    assert_placement_completion(scene, "CP02", state)


def test_cp03_completion(placement_state):
    state = placement_state
    scene = CP03Scene.__new__(CP03Scene)
    scene._tick = 1
    scene._spec = SimpleNamespace()
    scene._sources = ("plate_a", "plate_b")
    scene._terminal_placements = {
        path: {"world_z_m": row["position"][2]} for path, row in zip(scene._sources, state.bodies)
    }
    scene._ns = {"carriage_base": (0.0, 0.0, 0.0)}
    scene._touch = lambda path, robot_only: False
    scene.evidence = lambda tick: SimpleNamespace(values={
        "task_success": np.bool_(state.full),
        "credited_plates": state.credit,
        "wrong_or_extra_items": state.wrong,
    })

    assert_placement_completion(scene, "CP03", state)


def test_cp04_event_settlement():
    scene = CookingScene.__new__(CookingScene)
    scene._observed_evidence = lambda: SimpleNamespace()
    scene._ingredient_ceiling = lambda evidence: (np.int64(1), np.int64(1))

    assert scene.events_complete() is True
    assert completed(scene, "CP04") is True


def test_cp08_placement_counts_use_native_integers():
    scene = StructureScene.__new__(StructureScene)
    blocks = {
        "A": {"position": (0.0, 0.0, np.float64(-1)), "robot_contact": False},
        "B": {"position": (0.0, 0.0, np.float64(0)), "robot_contact": False},
    }
    scene.replay = SimpleNamespace(
        rows=[{"blocks": blocks, "support_measurements_complete": True}],
        config={"blocks": [{"id": name, "supports": []} for name in blocks],
                "table_z": 0.0, "level": "easy"},
    )
    scene.windows = {"A": SimpleNamespace(stable=np.bool_(False)),
                     "B": SimpleNamespace(stable=np.bool_(True))}

    current, available, settled = scene._placement_ceiling()
    assert type(current) is int and current == available == 1
    assert settled is True
    assert scene.is_complete() is False
    assert completed(scene, "CP08") is True


def test_cp09_color_counts_use_native_integers():
    scene = RestorationScene.__new__(RestorationScene)
    scene.support_z = 0.0
    scene.last = {"ink_contacts": [], "tools": {
        "penred": {"position_m": (0.0, 0.0, np.float64(-1)), "robot_contact": False},
        "penblue": {"position_m": (0.0, 0.0, np.float64(0)), "robot_contact": False},
    }}
    scene.replay = SimpleNamespace(annotated=True, result=lambda: {
        "measured_report_steps": [np.bool_(False), np.bool_(True)],
        "final_surface": {"per_color": [
            {"color": "red", "recall": np.float64(0)},
            {"color": "blue", "recall": np.float64(1)},
        ]},
    })

    current, maximum = scene._color_ceiling()
    assert type(current) is int and type(maximum) is int
    assert current == maximum == 1
    assert scene.is_complete() is False
    assert completed(scene, "CP09") is True


@pytest.mark.parametrize(
    "task_id, cls, target_key",
    [("PR1", RheostatScene, "target_ohm"), ("PR2", VoltageScene, "target_volt")],
)
@pytest.mark.parametrize("reading, expected", [(np.float64(10), True), (np.float64(0), False)])
def test_precision_completion(task_id, cls, target_key, reading, expected):
    scene = cls.__new__(cls)
    scene.spec = SimpleNamespace(config={target_key: 10.0}, difficulty="easy")
    scene._recorder = SimpleNamespace(last=reading)

    assert scene.is_success() is expected
    assert scene.is_complete() is expected
    assert completed(scene, task_id) is expected
