"""Development layout metadata and release verification."""
from importlib.resources import files
import hashlib
import json
from functools import lru_cache
from mind2act_eval.scoring import SCORING_VERSION


def _records(raw):
    data = json.loads(raw)
    if data.get('schema') != 'mind2act.public_clean_layouts.v1':
        raise ValueError('unsupported public layout catalogue schema')
    records = {(r['task_id'], r['difficulty'], r['instance_id']): r for r in data['records']}
    if len(records) != len(data['records']):
        raise ValueError('duplicate public layout identity')
    return records


@lru_cache(maxsize=1)
def catalogue():
    return _records(files('mind2act_eval.env_cfg').joinpath('public_layouts.json').read_bytes())


def _validate_clean(spec):
    if spec.variation.mode != 'clean' or 'test_source' in spec.config or 'fixed50_origin' in spec.config:
        raise ValueError('public development inputs must be clean train/validation layouts')


def validate(spec):
    """Check the development input boundary without pinning a seed or file digest.

    Task loaders validate their required parameters and scene assets. The shipped
    catalogue describes the bundled examples; it is not a runtime whitelist.
    """
    if spec.config.get('layout_split') == 'mini':
        from mind2act_eval.mini_layouts import validate as validate_mini
        return validate_mini(spec)
    _validate_clean(spec)
    records = catalogue()
    if spec.task_id not in {key[0] for key in records}:
        raise ValueError('unsupported development task: ' + spec.task_id)
    split = 'validation' if spec.config.get('layout_split') == 'validation' else 'train'
    return records.get((spec.task_id, spec.difficulty, spec.instance_id),
                       dict(task_id=spec.task_id, difficulty=spec.difficulty,
                            instance_id=spec.instance_id, split=split))


def verify(spec):
    """Verify an unmodified example against the released catalogue."""
    if spec.config.get('layout_split') == 'mini':
        from mind2act_eval.mini_layouts import validate as validate_mini
        return validate_mini(spec)
    from mind2act_eval.spec_identity import spec_digest
    raw = files('mind2act_eval.env_cfg').joinpath('public_layouts.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != 'a6bfecd129e79d56f5f7da633e59a8a9ca6aae361744297e8d7c030b720085ee':
        raise ValueError('public layout authority bytes differ')
    _validate_clean(spec)
    # Only the bytes checked above are authoritative. Development callers can edit cached rows.
    row = _records(raw).get((spec.task_id, spec.difficulty, spec.instance_id))
    if row is None or spec_digest(spec) != row['spec_sha256']:
        raise ValueError('layout differs from the released example')
    if row['split'] != spec.config.get('layout_split', 'train'):
        raise ValueError('public layout split differs')
    return row


def validate_pr_scoring_version(spec):
    """Only unchanged PR4, PR5 and PR6 examples may retain the original scoring label."""
    version = spec.config.get('scoring_version')
    if version == SCORING_VERSION:
        return
    if (spec.task_id not in ('PR4', 'PR5', 'PR6') or version != 'mind2act-final-scoring-20261105'
            or spec.config.get('layout_split', 'train') not in ('train', 'validation')):
        raise ValueError(f'{spec.task_id} scoring version mismatch')
    verify(spec)
