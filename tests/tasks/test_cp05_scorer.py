import pytest
from mind2act_eval.contracts import NativeEvidence
from mind2act_eval.tasks.CP05.scorer import score

NOTES = {"easy": 8, "medium": 8, "hard": 12}
N = NOTES


def good(d):
    n = NOTES[d]
    target = [11 + i % 7 for i in range(n)]
    tool = "single" if d == "easy" else "left"
    events = [dict(index=i, phase="replay", key=k, tool_id=tool, nib_contact=True,
                   press_tick=2000 + 100 * i, release_tick=2050 + 100 * i) for i, k in enumerate(target)]
    tools = [dict(tool_id="single", returned=True, released=True)] if d == "easy" else \
        [dict(tool_id=t, returned=True, released=True) for t in ("left", "right")]
    ev = dict(triggered_play=True, demonstration_completed=True, replay_events=events, all_keys_released=True,
              tools=tools, volume="MAX" if d == "hard" else "MID", failures=[], arms_withdrawn=True,
              play_tick=500, demonstration_completed_tick=1500,
              volume_max_released_tick=300 if d == "hard" else None)
    return dict(difficulty=d, target_keys=target, normal_termination=True, cp05_evidence=ev)


def run(v):
    return score(NativeEvidence("CP05", "i", 1, v))


def comp(s):
    return s.components["completion"]


@pytest.mark.parametrize("d", ["easy", "medium", "hard"])
def test_success_100(d):
    s = run(good(d))
    assert s.value == 100.0
    assert s.components["task_success"] is True
    assert comp(s) == {"k": N[d], "n": N[d], "ratio": 1.0}
    assert s.components["note_lcs"] == N[d]
    assert s.components["note_edit_credit"] == N[d]
    assert s.components["edit_distance"] == 0
    assert s.components["valid_press_count"] == N[d]
    assert s.components["invalid_press_count"] == 0
    assert s.components["raw_press_count"] == N[d]
    assert s.components["raw_note_lcs"] == N[d]


@pytest.mark.parametrize("d", ["easy", "medium", "hard"])
def test_t0_success_is_independent_of_legacy_termination_flag(d):
    v = good(d)
    v["normal_termination"] = False
    s = run(v)
    assert s.components["task_success"] is True and s.value == 100.0


def test_wrong_key_deducts_one_edit_unit_and_keeps_partial_credit():
    v = good("easy")
    v["cp05_evidence"]["replay_events"][3]["key"] = 28
    s = run(v)
    assert comp(s)["k"] == 7
    assert s.components["note_lcs"] == 7
    assert s.components["note_edit_credit"] == 7
    assert s.components["edit_distance"] == 1
    assert s.value == pytest.approx(15 * 7 / 8)
    assert s.components["task_success"] is False


def test_extra_press_deducts_one_edit_unit_and_prevents_full_success():
    v = good("easy")
    e = v["cp05_evidence"]
    e["replay_events"].append(dict(index=8, phase="replay", key=11, tool_id="single", nib_contact=True,
                                   press_tick=5000, release_tick=5050))
    s = run(v)
    assert s.components["note_lcs"] == 8
    assert s.components["edit_distance"] == 1
    assert s.components["note_edit_credit"] == 7
    assert comp(s)["k"] == 7
    assert s.value == pytest.approx(15 * 7 / 8)
    assert s.components["rack_return"] is True
    assert s.components["task_success"] is False


@pytest.mark.parametrize("d,prefix,cap", [
    ("easy", 5, 15),
    ("medium", 5, 10),
    ("hard", 6, 7),
])
def test_clean_prefix_progress_earns_exact_partial_credit(d, prefix, cap):
    v = good(d)
    v["cp05_evidence"]["replay_events"] = v["cp05_evidence"]["replay_events"][:prefix]
    s = run(v)
    assert s.components["note_lcs"] == prefix
    assert s.components["note_edit_credit"] == prefix
    assert s.components["edit_distance"] == N[d] - prefix
    assert comp(s)["k"] == prefix
    assert s.value == pytest.approx(cap * prefix / N[d])
    assert s.components["task_success"] is False


def test_notes_before_demonstration_end_do_not_count():
    v = good("medium")
    v["cp05_evidence"]["demonstration_completed_tick"] = 9999
    s = run(v)
    assert comp(s)["k"] == 0
    assert s.value == 0.0
    assert s.components["valid_press_count"] == 0
    assert s.components["raw_press_count"] == 0


def test_hard_max_after_play_loses_full_success_but_keeps_note_credit():
    v = good("hard")
    v["cp05_evidence"]["volume_max_released_tick"] = 800
    s = run(v)
    assert comp(s)["k"] == 12
    assert s.value == 7.0
    assert s.components["task_success"] is False


def test_shaft_press_is_excluded_and_blocks_full_success():
    v = good("easy")
    v["cp05_evidence"]["replay_events"][2]["nib_contact"] = False
    s = run(v)
    assert s.components["task_success"] is False
    assert s.components["valid_press_count"] == 7
    assert s.components["invalid_press_count"] == 1
    assert s.components["raw_press_count"] == 8
    assert s.components["raw_note_lcs"] == 8
    assert s.components["note_lcs"] == 7
    assert s.components["note_edit_credit"] == 7
    assert s.components["edit_distance"] == 1
    assert s.value == pytest.approx(15 * 7 / 8)


@pytest.mark.parametrize("bad_tool", ["other", "right", None])
def test_non_task_or_missing_tool_id_is_rejected_even_with_nib_flag(bad_tool):
    v = good("easy")
    event = v["cp05_evidence"]["replay_events"][0]
    if bad_tool is None:
        event.pop("tool_id")
    else:
        event["tool_id"] = bad_tool
    s = run(v)
    assert s.components["task_success"] is False
    assert s.components["valid_press_count"] == 7
    assert s.components["invalid_press_count"] == 1
    assert s.value == pytest.approx(15 * 7 / 8)


def test_supported_rack_return_requires_robot_release():
    v = good("medium")
    v["cp05_evidence"]["tools"][0]["released"] = False
    s = run(v)
    assert s.components["rack_return"] is False
    assert s.components["task_success"] is False
    assert s.value == 10.0


def test_wrong_target_length_rejected():
    v = good("hard")
    v["target_keys"] = v["target_keys"][:8]
    with pytest.raises(ValueError):
        run(v)


def test_exact_sequence_via_shaft_and_unreleased_mallet_scores_zero():
    """Exact target order with shaft-only contact and held mallet gets 0.0."""
    v = good("easy")
    e = v["cp05_evidence"]
    for r in e["replay_events"]:
        r["nib_contact"] = False
    for t in e["tools"]:
        t["returned"] = True
        t["released"] = False
    s = run(v)
    assert s.value == 0.0
    assert s.components["task_success"] is False
    assert s.components["rack_return"] is False
    assert s.components["valid_press_count"] == 0
    assert s.components["invalid_press_count"] == 8
    assert s.components["raw_press_count"] == 8
    assert s.components["raw_note_lcs"] == 8
    assert s.components["note_lcs"] == 0
    assert s.components["note_edit_credit"] == 0


@pytest.mark.parametrize("d", ["easy", "medium", "hard"])
@pytest.mark.parametrize("nib_contact,tool_override", [
    (False, "other"),
    (False, None),
    (True, None),
])
def test_wide_keyboard_sweep_scores_zero_even_if_target_is_subsequence(d, nib_contact, tool_override):
    """24-43 key spam sweeps cannot farm partial credit even with nib_contact=True."""
    v = good(d)
    target = v["target_keys"]
    tool = tool_override or ("single" if d == "easy" else "left")
    sweep_keys = []
    for k in target:
        sweep_keys.extend([0, k, 28])
    assert len(sweep_keys) >= 24
    v["cp05_evidence"]["replay_events"] = [
        dict(index=i, phase="replay", key=k, tool_id=tool, nib_contact=nib_contact,
             press_tick=2000 + 20 * i, release_tick=2010 + 20 * i)
        for i, k in enumerate(sweep_keys)
    ]
    s = run(v)
    assert s.value == 0.0
    assert s.components["task_success"] is False
    assert s.components["note_edit_credit"] == 0
    assert s.components["raw_note_lcs"] == len(target)
    if nib_contact and tool_override is None:
        assert s.components["note_lcs"] == len(target)
        assert s.components["edit_distance"] >= len(sweep_keys) - len(target)
    else:
        assert s.components["note_lcs"] == 0
        assert s.components["valid_press_count"] == 0
        assert s.components["invalid_press_count"] == len(sweep_keys)


def test_bare_gripper_and_unreleased_tools_on_hard_score_zero():
    v = good("hard")
    e = v["cp05_evidence"]
    e["arms_withdrawn"] = False
    e["all_keys_released"] = False
    for r in e["replay_events"]:
        r.update(tool_id="other", nib_contact=False, release_tick=None)
    for t in e["tools"]:
        t["released"] = False
    e["volume_max_tick"] = 300
    e["volume_max_released_tick"] = None
    e["failures"] = [dict(step=100, reason="required_mallet_not_held_during_demonstration")]
    s = run(v)
    assert s.value == 0.0
    assert s.components["task_success"] is False
    assert s.components["rack_return"] is False
    assert s.components["valid_press_count"] == 0
    assert s.components["invalid_press_count"] == 12
    assert s.components["raw_note_lcs"] == 12
