# HIRA-MPC

Code for the paper **"Hierarchical Interpretable Risk-Field Adaptive MPC for Autonomous Vehicles Under Deployment Shift"** (submitted to *IEEE Transactions on Intelligent Transportation Systems*).

HIRA-MPC is a four-layer controller for automated vehicles:

- **L1 perception:** a learned multimodal object risk field and velocity field, with cross-modal test-time adaptation.
- **L2 prediction and planning:** physics-informed field transport plus a learned residual, followed by event-triggered sampling-based planning.
- **L3 tracking:** level-set corridor MPC with online RLS identification of the longitudinal dynamics and of friction.
- **L4 safety:** a discrete-time control barrier function evaluated at the friction lower confidence bound.

This repository contains:
- the GPU-batched benchmark with seven deployment-shift families;
- HIRA-MPC and the eleven comparison methods;
- the pretrained weights;
- the raw results behind every figure and table in the paper;
- the scripts that regenerate them.

## Repository layout

```
HIRA-MPC/
├── hira/                     core package
│   ├── common.py             constants, grid, paths, utilities
│   ├── env.py                batched single-track simulator, sensors, traffic, deployment-shift families, metrics
│   ├── models.py             neural networks (field encoder, transport residual, baseline networks)
│   ├── ctrl_common.py        shared control blocks (planner, corridor, FISTA MPC, RLS, DCBF filter, tracker)
│   ├── hira_ctrl.py          the HIRA-MPC controller (Algorithm 1 of the paper)
│   ├── baselines.py          the eleven comparison methods
│   └── runner.py             closed-loop episode runner
├── scripts/
│   ├── train.py              demonstration collection and training of all learned components
│   ├── run_experiments.py    all closed-loop experiments of the paper
│   ├── run_subset.py         run main benchmark/sweeps for selected methods only (for parallel runs)
│   ├── merge_results.py      merge the outputs of run_subset.py
│   ├── make_figures.py       Figs. 4-10
│   ├── make_tables.py        Tables I-II and supplementary Table S3
│   ├── summarize_results.py  every number quoted in the text -> results/numbers.tex
│   └── smoke_test.py         quick installation check
├── mujoco/
│   └── render_mujoco.py      MuJoCo replay (Fig. 11)
├── results/
│   ├── models/               pretrained weights (*.pth) and raw results (*.json, *.npz)
│   ├── figures/              generated figures (PDF)
│   └── tables/               generated LaTeX tables
├── run_all.sh / run_all.ps1  full reproduction pipeline
└── requirements.txt
```

## Installation

Tested with Python 3.9.16, PyTorch 2.0.0 (CUDA 11.8), and an NVIDIA RTX 4080 (16 GB) on Windows 11. Linux works as well.

```bash
conda create -n hira python=3.9 -y
conda activate hira
pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended. The code also runs on the CPU, but the full benchmark is then impractically slow. Every command below is run from the repository root.

## Quick start

**1. Check the installation** (about 4 min on a GPU). This runs every method on a few nominal episodes with the shipped weights.
```bash
python scripts/smoke_test.py
```

**2. Regenerate all figures, tables, and numbers of the paper from the stored raw results** (about 1 min, no simulation).
```bash
python scripts/make_figures.py        # results/figures/fig_*.pdf  (Figs. 4-10)
python scripts/make_tables.py         # results/tables/tab_*.tex   (Tables I, II, S3)
python scripts/summarize_results.py   # results/numbers.tex        (all numbers in the text)
python mujoco/render_mujoco.py        # results/figures/fig_mujoco_popout.pdf (Fig. 11)
```

## Full reproduction

**1. Training (optional).** The weights in `results/models/*.pth` are those used in the paper. To retrain from scratch:
```bash
python scripts/train.py data      # nominal-condition demonstrations of the privileged expert (~2.3 GB, not shipped)
python scripts/train.py models    # field encoder, transport residual, and all learned baselines
```
Individual stages can also be run on their own: `enc`, `trans`, `wm`, `basis`, `diffdrive`, `diffplanner`, `bridgedrive`, `guideflow`. Note that `bridgedrive` reuses the anchors of `diffdrive`.

**2. Closed-loop experiments.** The experiments resume from existing entries, so delete or rename a result file to recompute it.

| Paper item | Command (`python scripts/run_experiments.py ...`) | Output in `results/models/` | Approx. time* |
|---|---|---|---|
| Table I, Fig. 4 (main benchmark) | `main` | `main_results.json` | 2-3 h |
| Fig. 5 (shift-severity sweeps) | `sweep` | `sweep_results.json` | 1-2 h |
| Fig. 6 (online adaptation) | `adapt` | `adapt_results.json` | 5 min |
| Fig. 7 (field prediction) | `transport` | `transport_results.json` | 3 min |
| Fig. 8 (fault isolation) | `faults` | `fault_results.json` | 3 min |
| Table II (ablation) | `ablation ablx abls` | `ablation_results.json` | 45 min |
| Fig. 9 (sensitivity) | `sens2` | `sens2_results.json` | 25 min |
| Fig. 10, t_c in Table I (computation) | `timing` | `timing_results.json` | 6 min |
| Fig. 11 (MuJoCo replay) | `mujoco`, then `python mujoco/render_mujoco.py` | `mujoco_traj.npz` | 5 min |

\*Measured on one RTX 4080.

Several methods can run in parallel, for example on two GPUs or in two processes:
```bash
python scripts/run_subset.py "DIAL-MPC,MBD" main,sweep sampling
python scripts/run_subset.py "GuideFlow,Diffusion Planner" main,sweep generative
python scripts/merge_results.py
```

`run_all.sh` (Linux) and `run_all.ps1` (Windows) execute the complete pipeline, from experiments to figures.

**Timing.** Measure computation times on an otherwise idle GPU; other processes on the same GPU inflate the timings.

**Determinism.** Seeds are fixed per family, so success rates and collision counts are reproduced exactly. Continuous metrics (risk exposure, speed, jerk) can differ by less than 1% between runs because of non-deterministic CUDA kernels.

## Methods

The method names used in the code (`scripts/run_experiments.py: METHODS`) are:
`HIRA-MPC`, `GuideFlow`, `BridgeDrive`, `DiffusionDrive`, `Diffusion Planner`, `DIAL-MPC`, `MBD`, `TD-MPC2`, `DRF`, `DCBF-MPC`, `RAMPC`, `Neural-Fly`.

All comparison methods are reimplemented within the same perception and actuation interface. Their implementation details are listed in Section S3 of the supplementary material.

## License

This project is released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{yin2026hiramp,
  title   = {Hierarchical Interpretable Risk-Field Adaptive {MPC} for Autonomous Vehicles Under Deployment Shift},
  author  = {Yin, Zilong and Zhou, Yuanqiang and Chen, Hong},
  journal = {IEEE Transactions on Intelligent Transportation Systems},
  note    = {submitted},
  year    = {2026}
}
```
