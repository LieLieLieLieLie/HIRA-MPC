"""All closed-loop experiments. Results (per-episode metrics, traces, logs) are stored in
results/models so that figures/tables can be regenerated without re-simulation."""
import sys, time, json, copy
import numpy as np
import torch
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))  # repository root
from hira.common import *
from hira.env import make_scenarios, DrivingEnv, episode_metrics
from hira.hira_ctrl import HIRA
from hira.baselines import make_baseline
from hira.models import FieldEncoder, TransportResidual
from hira.runner import run

METHODS = ['HIRA-MPC', 'GuideFlow', 'BridgeDrive', 'DiffusionDrive', 'Diffusion Planner', 'DIAL-MPC', 'MBD', 'TD-MPC2', 'DRF', 'DCBF-MPC', 'RAMPC', 'Neural-Fly']
LOGF = open(MOD / 'experiments_log.txt', 'a', encoding='utf-8')


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()


_ENC = None; _TR = None


def nets():
    global _ENC, _TR
    if _ENC is None:
        _ENC = FieldEncoder().to(DEV); _ENC.load_state_dict(torch.load(MOD / 'enc.pth')); _ENC.eval()
        _TR = TransportResidual().to(DEV); _TR.load_state_dict(torch.load(MOD / 'transport.pth')); _TR.eval()
    return _ENC, _TR


def make(name, B, cfg=None):
    if name == 'HIRA-MPC' or name.startswith('HIRA'):
        enc, tr = nets()
        return HIRA(B, enc, tr, cfg)
    return make_baseline(name, B)


SEEDS = {f: 1000 + 37 * i for i, f in enumerate(FAMILIES)}


def summarize(m):
    return {k: float(np.mean(v)) for k, v in m.items()}


# ------------------------------------------------------------------ E1 main benchmark
def exp_main(B=64, methods=METHODS, fams=FAMILIES, tag='main'):
    path = MOD / f'{tag}_results.json'
    res = load_json(path) if path.exists() else {}
    for fam in fams:
        for mth in methods:
            key = f'{mth}|{fam}'
            if key in res:
                continue
            seed_all(SEEDS[fam]); t0 = time.time()
            c = make(mth, B)
            out = run(c, fam, B, SEEDS[fam])
            res[key] = out['metrics']
            s = summarize(out['metrics'])
            log(f'[{tag}] {fam:8s} {mth:12s} succ {s["success"]:.3f} coll {s["collision"]:.3f} off {s["offroad"]:.3f} '
                f'risk {s["risk_exp"]:.3f} spd {s["avg_speed"]:.2f} ttc {s["min_ttc"]:.2f} jerk {s["rms_jerk"]:.2f} '
                f'E {s["energy"]:.1f} ms {s["step_ms"]:.1f} ({time.time()-t0:.0f}s)')
            save_json(res, path)
    return res


# ------------------------------------------------------------------ E2 fault isolation
def exp_faults(B=64):
    out = {}
    fam = 'nominal'
    for f in (0, 1, 2, 3):
        seed_all(500 + f)
        c = make('HIRA-MPC', B, dict(fault_pred=False))
        if f == 2:
            c.cfg['fault_pred'] = False
        ftime = 6.0

        class Hook:
            pass
        # prediction fault is internal to the L2 transport: switch on at t_fault
        def collect(env, obs, rl, xs, imu, vt, yt, u, c=c, f=f):
            if f == 2 and env.t >= ftime:
                c.cfg['fault_pred'] = True
        r = run(c, fam, B, 700 + f, fault=(f if f in (1, 3) else 0), t_fault=ftime, collect=collect, keep_logs=True)
        env = r['env']
        st = state_residual(env)
        out[f'HIRA|{f}'] = dict(r1=torch.stack(c.resid['r1'], 0).numpy().tolist(), r2=torch.stack(c.resid['r2'], 0).numpy().tolist(),
                                r3=torch.stack(c.resid['r3'], 0).numpy().tolist(), state=st.numpy().tolist(),
                                coll=env.collided.float().cpu().numpy().tolist())
        log(f'[fault] HIRA f={f} coll {env.collided.float().mean():.3f}')
        # black-box latent world model under the same faults
        seed_all(500 + f)
        tb = make('TD-MPC2', B)

        def collect2(env, obs, rl, xs, imu, vt, yt, u, tb=tb, f=f):
            if f == 2 and env.t >= ftime:
                tb.fault_dyn = True
        sc_mod = None
        r = run(tb, fam, B, 700 + f, fault=(f if f in (1, 3) else 0), t_fault=ftime, collect=collect2, keep_logs=True)
        env = r['env']
        lat = torch.stack(tb.resid, 0)
        out[f'TDMPC2|{f}'] = dict(latent=lat.numpy().tolist(), state=state_residual(env).numpy().tolist())
        log(f'[fault] TD-MPC2 f={f} done')
    save_json(out, MOD / 'fault_results.json')
    return out


def state_residual(env):
    """generic vehicle-state residual: measured acceleration vs nominal model one-step prediction."""
    from hira.baselines import nominal_derivs
    ego = torch.stack(env.log['ego'], 0); u = torch.stack(env.log['u'], 0)
    T, B = ego.shape[:2]
    one = torch.ones(B)
    res = []
    for k in range(1, T):
        d = nominal_derivs(ego[k - 1], u[k - 1, :, 0], u[k - 1, :, 1], VEH['mu0'] * one, one, 0.25 * one)
        acc = (ego[k, :, 3:6] - ego[k - 1, :, 3:6]) / DT
        res.append((acc - d[:, 3:6]).abs().sum(1))
    return torch.stack(res, 0)


# ------------------------------------------------------------------ E3 adaptation dynamics
def exp_adapt(B=48):
    out = {}
    for fam in ('lowmu', 'payload', 'sensor'):
        for name, cfg in (('HIRA-MPC', dict(log_field=True)), ('w/o adaptation', dict(adapt=False, log_field=True)),
                          ('w/o TTA', dict(tta=False, log_field=True))):
            seed_all(SEEDS[fam])
            c = make('HIRA-MPC', B, cfg)
            r = run(c, fam, B, SEEDS[fam], keep_logs=True)
            env = r['env']
            ego = torch.stack(env.log['ego'], 0); vtar = torch.stack(env.log['vtar'], 0)
            out[f'{name}|{fam}'] = dict(mu=torch.stack(c.mu_log, 0).numpy().tolist(), g=torch.stack(c.g_log, 0).numpy().tolist(),
                                       mu_true=env.s.mu.cpu().numpy().tolist(), g_true=(1 / env.s.mass).cpu().numpy().tolist(),
                                       field=torch.stack(c.fieldlog, 0).numpy().tolist(), metrics=r['metrics'],
                                       clear=torch.stack(env.log['clear'], 0).numpy().tolist())
            log(f'[adapt] {fam} {name} succ {np.mean(r["metrics"]["success"]):.3f} risk {np.mean(r["metrics"]["risk_exp"]):.3f}')
        for name in ('RAMPC', 'Neural-Fly'):
            seed_all(SEEDS[fam])
            c = make(name, B)
            mul = []
            orig = c.update_model

            def upd(xs, imu, u_prev, c=c, orig=orig, mul=mul):
                orig(xs, imu, u_prev)
                if hasattr(c, 'lat') and c.lat.enable:
                    mul.append(c.lat.mu(c.arx.dc_gain()).cpu())
            c.update_model = upd
            r = run(c, fam, B, SEEDS[fam], keep_logs=True)
            env = r['env']
            out[f'{name}|{fam}'] = dict(mu=torch.stack(mul, 0).numpy().tolist() if mul else [], metrics=r['metrics'],
                                       clear=torch.stack(env.log['clear'], 0).numpy().tolist())
            log(f'[adapt] {fam} {name} succ {np.mean(r["metrics"]["success"]):.3f}')
    save_json(out, MOD / 'adapt_results.json')
    return out


# ------------------------------------------------------------------ E4 computation
def exp_timing():
    out = {}
    for mth in METHODS:
        for B in (1, 8, 32, 128):
            seed_all(3)
            c = make(mth, B)
            scen = make_scenarios('popout', B, 77)
            env = DrivingEnv(scen)
            ts = []
            for k in range(120):
                obs, rl = env.observe(); xs = env.state_meas(); imu = env.imu(); vt, yt = env.targets()
                _sync(); t0 = time.perf_counter()
                u = c.act(obs, rl, xs, imu, vt, yt, env)
                _sync(); ts.append(time.perf_counter() - t0)
                env.step(u)
            ts = np.array(ts[20:]) * 1000
            out[f'{mth}|{B}'] = dict(mean=float(ts.mean()), p95=float(np.percentile(ts, 95)), all=ts.tolist())
            if mth == 'HIRA-MPC':
                out[f'layers|{B}'] = {k: (np.array(v[5:]) * 1000).tolist() for k, v in c.timing.items()}
            log(f'[timing] {mth} B={B} mean {ts.mean():.2f} ms p95 {np.percentile(ts, 95):.2f}')
    # single-rate variant of HIRA (all layers every step)
    for B in (1, 8, 32, 128):
        seed_all(3)
        c = make('HIRA-MPC', B, dict(enc_every=1, plan_every=1, tta_every=1))
        scen = make_scenarios('popout', B, 77); env = DrivingEnv(scen); ts = []
        for k in range(120):
            obs, rl = env.observe(); xs = env.state_meas(); imu = env.imu(); vt, yt = env.targets()
            _sync(); t0 = time.perf_counter()
            u = c.act(obs, rl, xs, imu, vt, yt, env)
            _sync(); ts.append(time.perf_counter() - t0); env.step(u)
        ts = np.array(ts[20:]) * 1000
        out[f'HIRA-single-rate|{B}'] = dict(mean=float(ts.mean()), p95=float(np.percentile(ts, 95)), all=ts.tolist())
        log(f'[timing] single-rate B={B} mean {ts.mean():.2f}')
    save_json(out, MOD / 'timing_results.json')


# ------------------------------------------------------------------ E5 ablation
ABL = {
    'HIRA-MPC (full)': {},
    'w/o multimodal field (object list)': dict(field='objlist', tta=False),
    'w/o physical transport (static field)': dict(transport='static'),
    'w/o learned transport residual': dict(transport='splat'),
    'w/o level-set corridor': dict(corridor=False),
    'w/o online adaptation': dict(adapt=False),
    'w/o test-time calibration': dict(tta=False),
    'w/o predict-correct fusion': dict(fuse=False),
    'w/o L4 safety filter': dict(cbf=False),
    'w/o event-triggered replanning': dict(event=False),
    'uniform 5 Hz execution': dict(mpc_every=4, enc_every=4, plan_every=4),
}


def exp_ablation(B=48):
    path = MOD / 'ablation_results.json'
    res = load_json(path) if path.exists() else {}
    for name, cfg in ABL.items():
        for fam in FAMILIES:
            key = f'{name}|{fam}'
            if key in res:
                continue
            seed_all(SEEDS[fam] + 1)
            c = make('HIRA-MPC', B, cfg)
            r = run(c, fam, B, SEEDS[fam] + 1)
            res[key] = r['metrics']
            s = summarize(r['metrics'])
            log(f'[abl] {name:40s} {fam:8s} succ {s["success"]:.3f} coll {s["collision"]:.3f} risk {s["risk_exp"]:.3f} spd {s["avg_speed"]:.2f}')
            save_json(res, path)


def exp_ablation_extra(B=64, reps=(11, 12)):
    """Extra episodes for the high-variance families (common random numbers across variants)."""
    path = MOD / 'ablation_results.json'
    res = load_json(path)
    done = res.setdefault('_extra', [])
    for rep in reps:
        for fam in ('popout', 'compound'):
            tag = f'{fam}|{rep}'
            if tag in done:
                continue
            for name, cfg in ABL.items():
                seed_all(SEEDS[fam] + rep)
                c = make('HIRA-MPC', B, cfg)
                r = run(c, fam, B, SEEDS[fam] + rep)
                key = f'{name}|{fam}'
                for k2, v in r['metrics'].items():
                    res[key].setdefault(k2, [])
                    res[key][k2] = list(res[key][k2]) + list(v)
                s = summarize(res[key])
                log(f'[ablx] {name:40s} {fam:8s} rep {rep} cum succ {s["success"]:.3f} n {len(res[key]["success"])}')
            done.append(tag)
            save_json(res, path)


def sweep_mod(kind, lvl):
    def f(s):
        if kind == 'mu':
            s.mu[:] = lvl
        elif kind == 'sensor':
            s.cam_sig[:] = 0.05 + 0.30 * lvl; s.fog[:] = 1e4 if lvl == 0 else 60.0 - 40.0 * lvl
            s.radar_drop[:] = 0.05 + 0.5 * lvl; s.speckle[:] = 0.03 * lvl
        elif kind == 'lag':
            s.tau_a[:] = 0.25 * lvl; s.delay[:] = int(min(3, round(lvl))); s.mass[:] = 1.0 + 0.3 * (lvl - 1)
    return f


STRESS = {'stress_mu': ('mu', 0.32, 'lowmu'), 'stress_sensor': ('sensor', 1.0, 'sensor'),
          'stress_lag': ('lag', 3.0, 'payload')}


def exp_ablation_stress(B=64):
    """Ablation under the most severe level of each shift sweep."""
    path = MOD / 'ablation_results.json'
    res = load_json(path)
    for sk, (kind, lvl, fam) in STRESS.items():
        for name, cfg in ABL.items():
            key = f'{name}|{sk}'
            if key in res:
                continue
            seed_all(5000)
            c = make('HIRA-MPC', B, cfg)
            r = run(c, fam, B, 5000 + int(lvl * 100), scen_mod=sweep_mod(kind, lvl))
            res[key] = r['metrics']
            s = summarize(r['metrics'])
            log(f'[abls] {name:40s} {sk:13s} succ {s["success"]:.3f} coll {s["collision"]:.3f} risk {s["risk_exp"]:.3f} '
                f'spd {s["avg_speed"]:.2f} serr {s["speed_err"]:.2f}')
            save_json(res, path)


# ------------------------------------------------------------------ E6 sensitivity


def exp_sens2(B=48):
    """sensitivity to the corridor level theta_c and the width beta of the friction confidence bound."""
    path = MOD / 'sens2_results.json'
    res = load_json(path) if path.exists() else {}
    for th in (0.2, 0.3, 0.4, 0.5, 0.6):
        for be in (0.0, 0.3, 0.6, 1.0, 2.0):
            key = f'{th}|{be}'
            if key in res:
                continue
            agg = {}
            for fam in ('lowmu', 'popout', 'compound'):
                seed_all(SEEDS[fam] + 2)
                c = make('HIRA-MPC', B, dict(theta_c=th, lcb_beta=be))
                r = run(c, fam, B, SEEDS[fam] + 2)
                for k2, v in r['metrics'].items():
                    agg.setdefault(k2, []).extend(v)
            res[key] = agg
            log(f'[sens2] th {th} beta {be} succ {np.mean(agg["success"]):.3f} risk {np.mean(agg["risk_exp"]):.3f} spd {np.mean(agg["avg_speed"]):.2f}')
            save_json(res, path)


# ------------------------------------------------------------------ E7 shift-severity sweeps
def exp_sweep(B=32, tag='sweep'):
    path = MOD / f'{tag}_results.json'
    res = load_json(path) if path.exists() else {}
    sweeps = {
        'mu': [(0.9, 'lowmu'), (0.7, 'lowmu'), (0.55, 'lowmu'), (0.42, 'lowmu'), (0.32, 'lowmu')],
        'sensor': [(0.0, 'sensor'), (0.25, 'sensor'), (0.5, 'sensor'), (0.75, 'sensor'), (1.0, 'sensor')],
        'lag': [(1.0, 'payload'), (1.5, 'payload'), (2.0, 'payload'), (2.5, 'payload'), (3.0, 'payload')],
    }

    def modf(kind, lvl):
        def f(s):
            if kind == 'mu':
                s.mu[:] = lvl
            elif kind == 'sensor':
                s.cam_sig[:] = 0.05 + 0.30 * lvl; s.fog[:] = 1e4 if lvl == 0 else 60.0 - 40.0 * lvl
                s.radar_drop[:] = 0.05 + 0.5 * lvl; s.speckle[:] = 0.03 * lvl
            elif kind == 'lag':
                s.tau_a[:] = 0.25 * lvl; s.delay[:] = int(min(3, round(lvl))); s.mass[:] = 1.0 + 0.3 * (lvl - 1)
        return f
    for kind, lv in sweeps.items():
        for lvl, fam in lv:
            for mth in METHODS:
                key = f'{kind}|{lvl}|{mth}'
                if key in res:
                    continue
                seed_all(4000)
                c = make(mth, B)
                r = run(c, fam, B, 4000 + int(lvl * 100), scen_mod=modf(kind, lvl))
                res[key] = r['metrics']
                log(f'[sweep] {kind} {lvl} {mth:12s} succ {np.mean(r["metrics"]["success"]):.3f} risk {np.mean(r["metrics"]["risk_exp"]):.3f}')
                save_json(res, path)


# ------------------------------------------------------------------ E8 transport prediction error vs horizon
def exp_transport(B=48):
    """open-loop prediction quality of the L2 field transport (static / splat / splat+residual), with both the
    learned (L1) field and the ground-truth field as input; target = GT future field on the same grid."""
    from hira.env import field_from_objects
    from hira.ctrl_common import PH, PDT
    out = {}
    stride = int(PDT / DT)
    for fam in ('nominal', 'popout', 'sensor'):
        seed_all(SEEDS[fam] + 5)
        c = make('HIRA-MPC', B)
        snaps = []

        def collect(env, obs, rl, xs, imu, vt, yt, u, c=c, snaps=snaps):
            if env.k % 20 == 10 and env.t < T_EP - PH * PDT - 0.1:
                Rg, Vg = env.gt_field()
                snaps.append((env.k, c.Robj.clone(), c.Vf.clone(), Rg.clone(), Vg.clone(), env.x[:, 0].clone()))
        r = run(c, fam, B, SEEDS[fam] + 5, keep_logs=True, collect=collect)
        env = r['env']; objlog = env.log['obj']
        rec = {}
        for src in ('learned', 'gt'):
            for mode in ('static', 'splat', 'full'):
                errs = np.zeros((len(snaps), PH)); ious = np.zeros((len(snaps), PH))
                for i, (k, R, Vf, Rg, Vg, ex) in enumerate(snaps):
                    R0, V0 = (R, Vf) if src == 'learned' else (Rg, Vg)
                    c.cfg['transport'] = mode
                    seq = c.predict_seq(R0, V0)
                    for h in range(1, PH + 1):
                        Rt, _ = field_from_objects(objlog[min(k + h * stride, len(objlog) - 1)].to(DEV), ex)
                        e = (seq[:, h] - Rt).abs()
                        m = (Rt > 0.3) | (seq[:, h] > 0.3)
                        errs[i, h - 1] = float((e * m).sum() / (m.sum() + 1))
                        ious[i, h - 1] = float((((seq[:, h] > 0.5) & (Rt > 0.5)).sum()) / ((((seq[:, h] > 0.5) | (Rt > 0.5)).sum()) + 1))
                c.cfg['transport'] = 'full'
                rec[f'{src}|{mode}'] = dict(err=errs.tolist(), iou=ious.tolist())
                log(f'[transport] {fam} {src} {mode} err@1s {errs[:, 3].mean():.3f} err@3s {errs[:, -1].mean():.3f} iou@3s {ious[:, -1].mean():.3f}')
        out[fam] = rec
    out['horizon_s'] = [PDT * h for h in range(1, PH + 1)]
    save_json(out, MOD / 'transport_results.json')


# ------------------------------------------------------------------ MuJoCo replay trajectories
def exp_mujoco_traj(B=24, fam='popout', seed=8801):
    out = {}
    for mth in METHODS:
        seed_all(seed)
        c = make(mth, B)

        def mod(s):
            s.ped[:] = True; s.mu[:] = 0.55; s.t_pop[:] = 3.2; s.pop_dx[:] = 27.0
        r = run(c, fam, B, seed, keep_logs=True, scen_mod=mod)
        env = r['env']
        out[mth] = dict(ego=torch.stack(env.log['ego'], 0).numpy(), obj=torch.stack(env.log['obj'], 0).numpy(),
                        u=torch.stack(env.log['u'], 0).numpy(), clear=torch.stack(env.log['clear'], 0).numpy(),
                        risk=torch.stack(env.log['risk'], 0).numpy(), ttc=torch.stack(env.log['ttc'], 0).numpy(),
                        coll=env.collided.cpu().numpy(), energy=env.energy.cpu().numpy())
        log(f'[mujoco-traj] {mth} coll {env.collided.float().mean():.2f}')
    np.savez_compressed(MOD / 'mujoco_traj.npz', **{f'{m}__{k}': v for m, d in out.items() for k, v in d.items()})


if __name__ == '__main__':
    # usage: python scripts/run_experiments.py main sweep adapt faults transport ablation ablx abls sens2 timing mujoco
    which = sys.argv[1:]
    fn = dict(main=exp_main, faults=exp_faults, adapt=exp_adapt, timing=exp_timing, ablation=exp_ablation,
              sweep=exp_sweep, mujoco=exp_mujoco_traj, transport=exp_transport,
              ablx=exp_ablation_extra, abls=exp_ablation_stress, sens2=exp_sens2)
    for w in which:
        t0 = time.time(); fn[w](); log(f'== {w} finished in {time.time()-t0:.0f}s')
