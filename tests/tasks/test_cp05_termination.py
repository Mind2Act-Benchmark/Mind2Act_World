import pytest

from mind2act_eval.tasks.CP05.scorer import score
from .test_cp05_scene import Demonstration, piano


def replay(level='easy', *, volume_before_start=True):
    scene, contacts = piano(level)
    w = scene.w
    if level == 'hard' and volume_before_start:
        w.volume.pos[1] = .07
    for tick in range(1, 181):
        scene.after_step(tick)
    w.button.pos[2] = .996
    scene.after_step(181)
    w.button.pos[2] = 1.
    end = w.clock.cue_start + len(w.clock.sequence) * w.clock.period_ticks
    scene.after_step(end)
    return scene, contacts


def finger_note(scene, contacts, note, *, release=True):
    key = scene.w.keys[note]
    contact = (f'/World/CP12/Keyboard/Keys/White{note:02d}', None, True, None)
    contacts.add(contact)
    key.pos[2] = .819
    scene.after_step(scene.tick + 1)
    if release:
        key.pos[2] = .822
        contacts.remove(contact)
        scene.after_step(scene.tick + 1)


def nib_note(scene, contacts, note, *, side='Left', release=True):
    path = scene.paths[side]
    held = (path, '/World/Robot' + side, False, 'link7')
    tip = (path + '/SoftTip', f'/World/CP12/Keyboard/Keys/White{note:02d}', False, None)
    key = scene.w.keys[note]
    contacts.add(held)
    contacts.add(tip)
    key.pos[2] = .819
    scene.after_step(scene.tick + 1)
    if release:
        key.pos[2] = .822
        contacts.remove(tip)
        scene.after_step(scene.tick + 1)


@pytest.mark.parametrize('level', ['easy', 'medium', 'hard'])
def test_finger_notes_score_zero_and_never_trigger_early_events_complete(level):
    scene, contacts = replay(level)
    for note in scene.w.clock.sequence:
        finger_note(scene, contacts, note)
    result = score(scene.evidence(scene.tick))
    assert result.value == 0.
    assert result.components['valid_press_count'] == 0
    assert result.components['invalid_press_count'] == len(scene.w.clock.sequence)
    assert result.components['raw_note_lcs'] == len(scene.w.clock.sequence)
    assert not scene.events_complete()
    assert not scene.is_complete()


@pytest.mark.parametrize('level,expected', [('easy', 15.), ('medium', 10.), ('hard', 7.)])
def test_lost_mallets_settle_after_valid_nib_notes(level, expected):
    scene, contacts = replay(level)
    sequence = scene.w.clock.sequence
    for note in sequence[:-1]:
        nib_note(scene, contacts, note)
        assert not scene.events_complete()
    nib_note(scene, contacts, sequence[-1])
    assert not scene.events_complete()
    # Drop mallet off the table after valid notes so return becomes impossible.
    contacts.clear()
    for body in scene.w.tools.values():
        body.pos[2] = .07
    scene.after_step(scene.tick + 1)
    before = scene.evidence(scene.tick)
    assert score(before).value == expected
    assert getattr(scene, 'irreversible_failure', lambda: None)() is None
    assert scene.events_complete() and not scene.is_complete()
    assert scene.evidence(scene.tick) == before


@pytest.mark.parametrize('z', [.57, .07])
def test_dip_with_robot_contact_does_not_make_rack_return_impossible(z):
    scene, contacts = replay()
    scene.w.tools['Left'].pos[2] = z
    contacts.add((scene.paths['Left'], None, True, None))
    for note in scene.w.clock.sequence:
        nib_note(scene, contacts, note)
    assert score(scene.evidence(scene.tick)).value == 15.
    assert not scene.events_complete()


def test_wrong_replay_can_continue_until_valid_notes_match_full_lcs():
    scene, contacts = replay()
    target = scene.w.clock.sequence
    for note in [28, *target[:-1]]:
        nib_note(scene, contacts, note)
    assert score(scene.evidence(scene.tick)).components['note_lcs'] == len(target) - 1
    assert not scene.events_complete()
    nib_note(scene, contacts, target[-1])
    result = score(scene.evidence(scene.tick))
    assert result.components['note_lcs'] == len(target)
    assert result.components['edit_distance'] == 1
    assert result.value == pytest.approx(15 * 7 / 8)
    assert scene.events_complete() and not scene.is_complete()


@pytest.mark.parametrize('volume_before_start', [False, True])
def test_hard_max_requires_an_irrecoverably_missed_start_gate(volume_before_start):
    scene, contacts = replay('hard', volume_before_start=volume_before_start)
    if not volume_before_start:
        scene.w.volume.pos[1] = .07
        scene.after_step(scene.tick + 1)
    for note in scene.w.clock.sequence:
        nib_note(scene, contacts, note)
    scene.w.volume.pos[1] = 0.
    scene.after_step(scene.tick + 1)
    assert score(scene.evidence(scene.tick)).value == 7.
    assert scene.events_complete() is not volume_before_start
    assert not scene.is_complete()


def test_exact_sequence_and_rack_return_remain_full_completion():
    demo = Demonstration()
    assert demo.finish().value == 100.
    assert demo.scene.events_complete() and demo.scene.is_complete()
