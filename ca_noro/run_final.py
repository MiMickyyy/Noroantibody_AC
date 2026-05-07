from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ca_noro.experiments import run_final_refinement


def main() -> int:
    result = run_final_refinement(ROOT)
    print('CA final refinement run complete.')
    print('Outputs:')
    for key, path in result['outputs'].items():
        print(f'  {key}: {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
