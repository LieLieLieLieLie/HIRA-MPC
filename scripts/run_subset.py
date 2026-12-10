"""Run the benchmark entries of selected methods only (main + sweep) into separate result files
(main_<suffix>, sweep_<suffix>) so that several runs can proceed in parallel; scripts/merge_results.py merges them.
usage: python scripts/run_subset.py "GuideFlow,BridgeDrive" main,sweep gf"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))  # repository root
import scripts.run_experiments as E

meths = sys.argv[1].replace('_', ' ').split(',')
what = sys.argv[2].split(',') if len(sys.argv) > 2 else ['main', 'sweep']
suf = sys.argv[3] if len(sys.argv) > 3 else None
if 'main' in what:
    E.exp_main(methods=meths, tag=f'main_{suf}' if suf else 'main')
if 'sweep' in what:
    E.METHODS = meths
    E.exp_sweep(tag=f'sweep_{suf}' if suf else 'sweep')
E.log(f'== run_new {meths} {what} done')
