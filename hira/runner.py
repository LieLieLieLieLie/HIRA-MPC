"""Closed-loop episode runner shared by all controllers."""
import time
import numpy as np
import torch
from .common import *
from .env import make_scenarios, DrivingEnv, episode_metrics


def run(ctrl, family, B, seed, record=True, keep_logs=False, fault=0, t_fault=6.0, scen_mod=None, collect=None):
    scen = make_scenarios(family, B, seed)
    if fault:
        scen.fault[:] = fault; scen.t_fault[:] = t_fault
    if scen_mod is not None:
        scen_mod(scen)
    env = DrivingEnv(scen, record=record)
    times = []
    for k in range(N_STEPS):
        obs, rl = env.observe()
        xs = env.state_meas(); imu = env.imu(); vt, yt = env.targets()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        u = ctrl.act(obs, rl, xs, imu, vt, yt, env)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if collect is not None:
            collect(env, obs, rl, xs, imu, vt, yt, u)
        env.step(u)
    m = episode_metrics(env)
    m['step_ms'] = [1000 * float(np.mean(times)) / 1.0] * B
    out = dict(metrics=m, env=env if keep_logs else None)
    return out
