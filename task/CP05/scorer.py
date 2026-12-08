"""CP05 physical key edges, valid-nib edit-distance credit and strict rack return."""
from collections import Counter

from mind2act_eval.contracts import NativeEvidence, Score
from mind2act_eval.scoring import SCORING_VERSION, cp_score_from_completion, lcs_length

NOTES = {'easy': 8, 'medium': 8, 'hard': 12}
TOOLS = {'easy': ('single',), 'medium': ('left', 'right'), 'hard': ('left', 'right')}


def _edit_distance(actual, expected):
    """Deterministic Levenshtein edit distance between two key sequences."""
    prev = list(range(len(expected) + 1))
    for i, a in enumerate(actual, 1):
        curr = [i]
        for j, b in enumerate(expected, 1):
            cost = 0 if a == b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def score(evidence: NativeEvidence) -> Score:
    v = evidence.values
    difficulty = v['difficulty']
    target = tuple(v['target_keys'])
    if difficulty not in NOTES or len(target) != NOTES[difficulty]:
        raise ValueError('CP05 difficulty/target note count differs')
    e = v['cp05_evidence']
    hard = difficulty == 'hard'
    play, demo = e['play_tick'], e['demonstration_completed_tick']
    play_ok = bool(e['triggered_play'] and play is not None)
    events = tuple(e['replay_events'])
    if any(b['press_tick'] < a['press_tick'] for a, b in zip(events, events[1:])):
        raise ValueError('CP05 physical key events must be chronological')
    post_ok = bool(play_ok and e['demonstration_completed'] and demo is not None)
    post_events = tuple(r for r in events if post_ok and r['press_tick'] >= demo)
    valid_tools = set(TOOLS[difficulty])
    valid_events = tuple(
        r for r in post_events
        if r.get('nib_contact') is True and r.get('tool_id') in valid_tools
    )
    invalid_press_count = len(post_events) - len(valid_events)
    all_post_keys = tuple(r['key'] for r in post_events)
    valid_keys = tuple(r['key'] for r in valid_events)
    raw_note_lcs = lcs_length(all_post_keys, target)
    note_lcs = lcs_length(valid_keys, target)
    edit_distance = _edit_distance(valid_keys, target)
    note_k = max(0, len(target) - edit_distance)
    tools = tuple(e['tools'])
    returned = bool(
        Counter(t['tool_id'] for t in tools) == Counter(TOOLS[difficulty])
        and all(bool(t.get('returned')) and bool(t.get('released')) for t in tools)
    )
    max_tick = e.get('volume_max_tick', e.get('volume_max_released_tick'))
    max_ok = bool(e['volume'] == 'MAX' and max_tick is not None and play is not None and max_tick < play)
    success = bool(
        play_ok
        and returned
        and (max_ok if hard else True)
        and valid_keys == target
        and len(events) == len(target)
        and len(post_events) == len(target)
        and invalid_press_count == 0
    )
    return cp_score_from_completion(
        success,
        note_k,
        len(target),
        difficulty=difficulty,
        components={
            'scoring_version': SCORING_VERSION,
            'note_lcs': note_lcs,
            'note_edit_credit': note_k,
            'edit_distance': edit_distance,
            'valid_press_count': len(valid_events),
            'invalid_press_count': invalid_press_count,
            'raw_press_count': len(post_events),
            'raw_note_lcs': raw_note_lcs,
            'play': play_ok,
            'rack_return': returned,
            'max_before_play_and_at_t0': max_ok if hard else None,
        },
    )
