"""Merge main_<suffix>/sweep_<suffix> result files into main_results.json / sweep_results.json."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))  # repository root
from hira.common import *

for base in ('main', 'sweep'):
    dst = MOD / f'{base}_results.json'
    res = load_json(dst)
    for f in sorted(MOD.glob(f'{base}_*_results.json')):
        part = load_json(f)
        new = [k for k in part if k not in res]
        res.update(part)
        print(f'{f.name}: +{len(new)} entries')
    save_json(res, dst)
