"""Quick installation check (~2-5 min on a GPU): every method drives a few nominal episodes with the shipped weights.
usage: python scripts/smoke_test.py"""
import sys, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))  # repository root
import numpy as np
from hira.common import seed_all, DEV
from hira.runner import run
import scripts.run_experiments as E

if __name__ == '__main__':
    print('device:', DEV)
    for m in E.METHODS:
        seed_all(0); t0 = time.time()
        r = run(E.make(m, 4), 'nominal', 4, 123)
        print(f'{m:18s} success {np.mean(r["metrics"]["success"]):.2f}  ({time.time() - t0:.0f} s)', flush=True)
    print('smoke test passed')
