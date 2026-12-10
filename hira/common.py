"""Shared constants, device and utilities for HIRA-MPC experiments."""
import math, os, json, random
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
FIG = RES / 'figures'
MOD = RES / 'models'
TAB = RES / 'tables'
for _d in (FIG, MOD, TAB):
    _d.mkdir(parents=True, exist_ok=True)

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------- simulation ----------------
DT = 0.05            # control / simulation step (20 Hz)
T_EP = 16.0          # episode horizon (s)
N_STEPS = int(round(T_EP / DT))
LANE_W = 3.6
ROAD_HALF = 5.4
LANE_C = (-3.6, 0.0, 3.6)
EGO_L, EGO_W = 4.6, 1.9
G = 9.81

VEH = dict(m0=1500.0, Iz0=2250.0, lf=1.2, lr=1.4, B=10.0, C=1.3, mu0=0.9,
           tau_d=0.08, cd=0.40, crr=0.012, dmax=0.48, drate=0.7, amax=3.0, amin=-8.0)

# ---------------- risk-field grid (road frame, ego-relative in x) ----------------
GX, GY = 64, 24
X0, X1 = -16.0, 80.0
Y0, Y1 = -6.0, 6.0
DXC = (X1 - X0) / GX
DYC = (Y1 - Y0) / GY
XC = torch.tensor([X0 + DXC * (i + 0.5) for i in range(GX)])
YC = torch.tensor([Y0 + DYC * (j + 0.5) for j in range(GY)])
K_OBJ = 6           # object slots
FAMILIES = ['nominal', 'lowmu', 'payload', 'sensor', 'popout', 'task', 'compound']
FAM_LABEL = {'nominal': 'Nominal', 'lowmu': 'Low friction', 'payload': 'Payload/lag',
             'sensor': 'Sensor degradation', 'popout': 'Sudden obstacle', 'task': 'Task switch',
             'compound': 'Compound shift'}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1)


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def to_norm(v, lo, hi):
    """map physical coordinate to grid_sample normalized coord (align_corners=False)."""
    return (v - lo) / (hi - lo) * 2.0 - 1.0
