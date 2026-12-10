# Full reproduction pipeline (run from the repository root). Retraining is optional: uncomment the first two lines.
$ErrorActionPreference = 'Stop'
# python scripts/train.py data
# python scripts/train.py models
python scripts/run_experiments.py main sweep adapt transport faults ablation ablx abls sens2 timing mujoco
python scripts/make_figures.py
python scripts/make_tables.py
python scripts/summarize_results.py
python mujoco/render_mujoco.py
