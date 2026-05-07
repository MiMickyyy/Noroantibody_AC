from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml


def load_layout(path: Path, id_to_code: Dict[str, int]) -> Tuple[np.ndarray, dict]:
    with path.open('r', encoding='utf-8') as handle:
        cfg = yaml.safe_load(handle)
    n_rows, n_cols = cfg['grid_shape']
    arr = np.full((n_rows, n_cols), id_to_code[cfg['background_class']], dtype=np.int16)
    for region in cfg['regions']:
        code = id_to_code[region['patch_class']]
        if region['shape'] != 'rect':
            raise ValueError(f"Unsupported region shape: {region['shape']}")
        arr[region['r0']:region['r1'], region['c0']:region['c1']] = code
    return arr, cfg


def save_layout_csv(layout: np.ndarray, path: Path) -> None:
    np.savetxt(path, layout, fmt='%d', delimiter=',')
