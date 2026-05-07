from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple
import yaml


def load_yaml(path: Path):
    with path.open('r', encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def load_patch_classes(path: Path) -> Tuple[List[dict], Dict[str, int], Dict[int, str]]:
    data = load_yaml(path)['patch_classes']
    id_to_code = {row['id']: int(row['code']) for row in data}
    code_to_id = {int(row['code']): row['id'] for row in data}
    return data, id_to_code, code_to_id


def load_candidate_summary(path: Path) -> List[dict]:
    with path.open('r', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def load_candidate_parameters(path: Path) -> Dict[str, dict]:
    params: Dict[str, dict] = {}
    with path.open('r', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            cand = row['candidate_label']
            params.setdefault(cand, {'bind_weight': {}, 'stabilize_weight': {}})
            name = row['parameter_name']
            if row['scope'] == 'candidate_patch':
                params[cand][name][row['patch_class_id']] = float(row['value'])
            else:
                params[cand][name] = float(row['value'])
    return params


def load_candidate_groups(path: Path) -> dict:
    return load_yaml(path)


def load_experiment_config(path: Path) -> dict:
    return load_yaml(path)
