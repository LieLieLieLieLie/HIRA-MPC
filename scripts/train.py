"""Offline stage: collect nominal-condition demonstrations with the privileged hierarchy
and train all learned modules (HIRA L1 encoder & L2 transport residual; comparison models)."""
import sys, time, math, json
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))  # repository root
from hira.common import *
from hira.env import make_scenarios, DrivingEnv
from hira.hira_ctrl import HIRA
from hira.models import *
from hira.ctrl_common import road_field, PDT, PH

LOG = open(MOD / 'train_log.txt', 'a', encoding='utf-8')


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


# ------------------------------------------------------------------ data collection
def collect(fams=('nominal', 'popout', 'payload', 'sensor'), B=32, seeds=(11, 12), every=2):
    data = dict(obs=[], R=[], Vf=[], u=[], ulab=[], ego=[], obj=[], vt=[], yt=[], cost=[], imu=[], done=[])
    for fam in fams:
        for sd in seeds:
            t0 = time.time()
            scen = make_scenarios(fam, B, sd, train=True)
            env = DrivingEnv(scen)
            ex = HIRA(B, cfg=dict(privileged=True, field='gt'))
            noisy = (torch.arange(B, device=DEV) % 2 == 1)
            ou = torch.zeros(B, 2, device=DEV)
            E = {k: [] for k in data}
            for k in range(N_STEPS):
                obs, rl = env.observe(); xs = env.state_meas(); imu = env.imu(); vt, yt = env.targets()
                u = ex.act(obs, rl, xs, imu, vt, yt, env)
                ou = 0.85 * ou + torch.randn_like(ou) * torch.tensor([0.6, 0.012], device=DEV)
                ue = torch.where(noisy[:, None], u + ou, u)
                R, Vf = env.gt_field()
                # step cost used by latent world-model baselines
                er = env.ego_risk()
                lane = torch.where(torch.isfinite(yt), (env.x[:, 1] - torch.nan_to_num(yt)).abs(), torch.zeros_like(yt))
                cost = 5 * er + 0.02 * (env.x[:, 3] - vt) ** 2 + 0.3 * lane + 0.01 * ue[:, 0] ** 2 + 30 * env.done.float()
                E['obs'].append(obs.half().cpu()); E['R'].append(R.half().cpu()); E['Vf'].append(Vf.half().cpu())
                E['u'].append(ue.cpu()); E['ulab'].append(u.cpu()); E['ego'].append(env.x.cpu()); E['obj'].append(env.o.cpu().clone())
                E['vt'].append(vt.cpu()); E['yt'].append(yt.cpu()); E['cost'].append(cost.cpu()); E['imu'].append(imu.cpu())
                E['done'].append(env.done.cpu())
                env.step(ue)
            for kk in E:
                data[kk].append(torch.stack(E[kk], 1))   # B,T,...
            log(f'collect {fam} seed {sd}: collisions {env.collided.float().mean():.2f} ({time.time()-t0:.0f}s)')
    D = {k: torch.cat(v, 0) for k, v in data.items()}
    return D


def dyn_dataset(B=64, seeds=(21, 22, 23)):
    """ego transitions under diverse physical conditions (for the Neural-Fly basis) and nominal
    conditions (GP / Koopman)."""
    out = {}
    for tag, div in (('nominal', False), ('diverse', True)):
        S, U, NX, IMU, P = [], [], [], [], []
        for sd in seeds:
            scen = make_scenarios('nominal', B, sd, train=True)
            if div:
                g = torch.Generator(device=DEV); g.manual_seed(sd + 100)
                scen.mu = 0.3 + 0.65 * torch.rand(B, generator=g, device=DEV)
                scen.mass = 1.0 + 0.8 * torch.rand(B, generator=g, device=DEV)
                scen.tau_a = 0.25 + 0.35 * torch.rand(B, generator=g, device=DEV)
                scen.delay = torch.randint(1, 4, (B,), generator=g, device=DEV)
            env = DrivingEnv(scen)
            ex = HIRA(B, cfg=dict(privileged=True, field='gt'))
            ou = torch.zeros(B, 2, device=DEV)
            for k in range(N_STEPS):
                obs, rl = env.observe(); xs = env.state_meas(); imu = env.imu(); vt, yt = env.targets()
                u = ex.act(obs, rl, xs, imu, vt, yt, env)
                ou = 0.9 * ou + torch.randn_like(ou) * torch.tensor([0.8, 0.02], device=DEV)
                ue = u + ou
                s0 = env.x.clone()
                env.step(ue)
                S.append(s0.cpu()); U.append(ue.cpu()); NX.append(env.x.cpu()); IMU.append(env.acc.cpu())
                P.append(torch.stack([scen.mu, scen.mass, scen.tau_a, scen.delay.float()], 1).cpu())
        out[tag] = dict(S=torch.stack(S, 1), U=torch.stack(U, 1), NX=torch.stack(NX, 1), ACC=torch.stack(IMU, 1), P=torch.stack(P, 1))
        log(f'dyn dataset {tag}: {out[tag]["S"].shape}')
    return out


# ------------------------------------------------------------------ helpers
def future_field(obj_seq, ego_x0, h_steps):
    """GT object field at future step anchored at ego_x0 grid. obj_seq [N,K,9]."""
    from hira.env import field_from_objects
    return field_from_objects(obj_seq, ego_x0)


# ------------------------------------------------------------------ sensor augmentation (shared by all learned models)
def augment(o):
    B = o.shape[0]
    sig = 0.02 + 0.08 * torch.rand(B, 1, 1, device=o.device)
    xr = XC.to(o.device)[None, :, None].clamp(min=0)
    fog = torch.where(torch.rand(B, 1, 1, device=o.device) < 0.5, torch.full((B, 1, 1), 1e4, device=o.device),
                      45.0 + 55.0 * torch.rand(B, 1, 1, device=o.device))
    cam = o[:, 0] * torch.exp(-xr / fog) + sig * torch.randn_like(o[:, 0])
    sp = torch.rand_like(cam) < 0.004 * torch.rand(B, 1, 1, device=o.device)
    cam = torch.where(sp, 0.3 + 0.5 * torch.rand_like(cam), cam).clamp(0, 1)
    o = o.clone(); o[:, 0] = cam
    drop = torch.rand(B, device=o.device) < 0.3
    if drop.any():
        x0 = torch.randint(0, GX - 16, (B,), device=o.device)
        m = torch.ones(B, GX, GY, device=o.device)
        ii = torch.arange(GX, device=o.device)[None]
        cut = (ii >= x0[:, None]) & (ii < x0[:, None] + 16) & drop[:, None]
        m = torch.where(cut[:, :, None].expand(B, GX, GY), torch.zeros_like(m), m)
        o[:, 2:5] = o[:, 2:5] * m[:, None]
    return o

# ------------------------------------------------------------------ trainers
def train_encoder(D, iters=10000, bs=128):
    enc = FieldEncoder().to(DEV)
    opt = torch.optim.AdamW([p for n, p in enc.named_parameters() if not n.startswith('tta')], lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=iters)
    obs = D['obs'].flatten(0, 1); R = D['R'].flatten(0, 1); Vf = D['Vf'].flatten(0, 1)
    N = obs.shape[0]
    # frame-level re-sampling: frames containing a vulnerable road user or debris inside the grid
    ob = D['obj'].flatten(0, 1); xr = ob[..., 0] - D['ego'].flatten(0, 1)[:, None, 0]
    hard = ((ob[..., 6] > 0.5) & (ob[..., 7] >= 1) & (xr > X0) & (xr < X1)).any(1).float()
    pw = 1.0 + 4.0 * hard
    log(f'enc hard-frame ratio {hard.mean().item():.3f}')
    for it in range(iters):
        idx = torch.multinomial(pw, bs, replacement=True)
        o = obs[idx].to(DEV).float(); r = R[idx].to(DEV).float(); v = Vf[idx].to(DEV).float()
        o = augment(o)
        Rp, Vp, lg = enc(o)
        # occupancy-weighted, focal-modulated BCE (hard-pixel emphasis on small objects)
        w = 1 + 4 * (r > 0.1).float() + 6 * (torch.sigmoid(lg) - r).abs().detach()
        l1 = (F.binary_cross_entropy_with_logits(lg, r, reduction='none') * w).mean()
        m = (r > 0.05).float()
        l2 = ((Vp - v).abs()[:, 0] * m).sum() / (m.sum() + 1) / 10 + ((Vp - v).abs()[:, 1] * m).sum() / (m.sum() + 1) / 2
        loss = l1 + l2
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 1000 == 0 or it == iters - 1:
            mae = (Rp - r).abs().mean().item()
            log(f'enc it {it} loss {loss.item():.4f} mae {mae:.4f}')
    torch.save(enc.state_dict(), MOD / 'enc.pth')
    return enc


def train_transport(D, iters=4000, bs=64):
    tr = TransportResidual().to(DEV)
    opt = torch.optim.AdamW(tr.parameters(), lr=1e-3)
    Ne, T = D['obj'].shape[:2]
    stride = int(PDT / DT)
    for it in range(iters):
        e = torch.randint(0, Ne, (bs,)); t = torch.randint(0, T - 13 * stride, (bs,))
        h = int(torch.randint(1, 13, (1,)))
        obj0 = D['obj'][e, t].to(DEV); objh = D['obj'][e, t + h * stride].to(DEV)
        ex0 = D['ego'][e, t, 0].to(DEV)
        R0, V0 = future_field(obj0, ex0, 0)
        Rh, _ = future_field(objh, ex0, h)
        R0n = (R0 + 0.03 * torch.randn_like(R0)).clamp(0, 1)
        Rs = splat(R0n, V0, h * PDT)
        Rp = tr(Rs, R0n, V0, h)
        loss = F.binary_cross_entropy(Rp.clamp(1e-4, 1 - 1e-4), Rh)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 1000 == 0 or it == iters - 1:
            base = F.binary_cross_entropy(Rs.clamp(1e-4, 1 - 1e-4), Rh).item()
            log(f'transport it {it} h {h} loss {loss.item():.4f} splat-only {base:.4f}')
    torch.save(tr.state_dict(), MOD / 'transport.pth')
    return tr


def train_wm(D, iters=6000, bs=128, Hs=5):
    wm = LatentWM().to(DEV); tgt = LatentWM().to(DEV); tgt.load_state_dict(wm.state_dict())
    opt = torch.optim.AdamW(wm.parameters(), lr=1e-3)
    obs = D['obs']; u = D['u']; cost = D['cost']; vt = D['vt']; done = D['done']
    Ne, T = obs.shape[:2]
    # 0.1 s latent steps (2 sim steps); value = discounted cost-to-go over remaining data
    c2 = cost.view(Ne, T // 2, 2).sum(-1)
    u2 = u.view(Ne, T // 2, 2, 2).mean(2)
    ul2 = D['ulab'][:, ::2]
    ob2 = obs[:, ::2]; vt2 = vt[:, ::2]; eg2 = D['ego'][:, ::2]; yt2 = D['yt'][:, ::2]
    ef = lambda e, t: ego_feat(eg2[e, t].to(DEV), vt2[e, t].to(DEV), yt2[e, t].to(DEV))
    gam = 0.95
    val = torch.zeros_like(c2); run = torch.zeros(Ne)
    for t in range(T // 2 - 1, -1, -1):
        run = c2[:, t] + gam * run; val[:, t] = run
    T2 = T // 2
    # prioritised sampling of risk-relevant transitions (rare in demonstrations)
    hw = (1.0 + 6.0 * (c2[:, :T2 - Hs - 1] > 0.5).float() * (~done[:, ::2][:, :T2 - Hs - 1]).float()).flatten()
    for it in range(iters):
        ii = torch.multinomial(hw, bs, replacement=True); e = ii // (T2 - Hs - 1); t = ii % (T2 - Hs - 1)
        z = wm.encode(augment(ob2[e, t].to(DEV).float()), ef(e, t))
        loss = 0
        for h in range(Hs):
            a = u2[e, t + h].to(DEV); v_ = vt2[e, t + h].to(DEV)[:, None] / 20.0
            a_n = torch.stack([a[:, 0] / 5.0, a[:, 1] / 0.3], 1)
            zn, cp = wm.step(z, a_n, v_)
            with torch.no_grad():
                zt = tgt.encode(augment(ob2[e, t + h + 1].to(DEV).float()), ef(e, t + h + 1))
            loss = loss + (0.9 ** h) * (((zn - zt) ** 2).mean() + 0.5 * F.smooth_l1_loss(cp, c2[e, t + h].to(DEV))
                                        + 0.1 * F.smooth_l1_loss(wm.val(torch.cat([z, v_], -1))[:, 0] / 10, val[e, t + h].to(DEV) / 10)
                                        + 0.5 * F.smooth_l1_loss(wm.pi(torch.cat([z, v_], -1)), torch.stack([ul2[e, t + h, 0] / 5.0, ul2[e, t + h, 1] / 0.3], 1).to(DEV) * torch.tensor([2.0, 6.0], device=DEV)))
            z = zn
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(wm.parameters(), 10); opt.step()
        with torch.no_grad():
            for p, q in zip(wm.parameters(), tgt.parameters()):
                q.mul_(0.99).add_(0.01 * p)
        if it % 1000 == 0 or it == iters - 1:
            log(f'wm it {it} loss {loss.item():.4f}')
    torch.save(wm.state_dict(), MOD / 'tdmpc2_wm.pth')
    return wm


def chunk_batch(D, bs, Tmax):
    Ne = D['obs'].shape[0]
    e = torch.randint(0, Ne, (bs,)); t = torch.randint(0, Tmax, (bs,))
    idx = t[:, None] + CH_STRIDE * torch.arange(CH_H)[None]
    y = act_norm(D['ulab'][e[:, None], idx].to(DEV))                         # bs,H,2
    o = augment(D['obs'][e, t].to(DEV).float())
    eg = ego_feat(D['ego'][e, t].to(DEV), D['vt'][e, t].to(DEV), D['yt'][e, t].to(DEV))
    return o, eg, y


def train_diffdrive(D, iters=12000, bs=128, K=20):
    T = D['obs'].shape[1]; Tmax = T - CH_STRIDE * (CH_H - 1) - 1
    net = DiffusionDriveNet(K=K).to(DEV)
    # anchors: k-means on demonstrated action chunks
    Ne = D['obs'].shape[0]
    e = torch.randint(0, Ne, (40000,)); t = torch.randint(0, Tmax, (40000,))
    Y = act_norm(D['ulab'][e[:, None], t[:, None] + CH_STRIDE * torch.arange(CH_H)[None]].to(DEV)).flatten(1)
    C = Y[torch.randperm(Y.shape[0], device=DEV)[:K]].clone()
    for _ in range(50):
        lab = torch.cdist(Y, C).argmin(1)
        for k in range(K):
            m = lab == k
            C[k] = Y[m].mean(0) if m.any() else Y[torch.randint(0, Y.shape[0], (1,))].squeeze(0)
    net.anchors.copy_(C.view(K, CH_H, 2))
    log(f'diffdrive anchors: cluster sizes {torch.bincount(torch.cdist(Y, C).argmin(1), minlength=K).tolist()}')
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=iters)
    for it in range(iters):
        o, eg, y = chunk_batch(D, bs, Tmax)
        tok = net.cond(o, eg)
        tt = torch.randint(0, net.t_trunc + 1, (bs,), device=DEV)
        xt = net.noisy_anchors(bs, tt)
        x0, sc = net.denoise(xt, tt, tok)
        pos = ((net.anchors[None] - y[:, None]) ** 2).flatten(2).sum(-1).argmin(1)       # closest anchor
        reg = (x0[torch.arange(bs), pos] - y).abs().mean()
        cls = F.cross_entropy(sc, pos)
        loss = reg + 0.5 * cls
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        if it % 1000 == 0 or it == iters - 1:
            log(f'diffdrive it {it} loss {loss.item():.4f} reg {reg.item():.4f} cls {cls.item():.4f}')
    torch.save(net.state_dict(), MOD / 'diffdrive.pth')


def train_diffplanner(D, iters=12000, bs=128):
    T = D['obs'].shape[1]; Tmax = T - CH_STRIDE * (CH_H - 1) - 1
    net = DiffusionPlannerNet().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=iters)
    for it in range(iters):
        o, eg, y = chunk_batch(D, bs, Tmax)
        tok = net.cond(o, eg)
        tt = torch.randint(0, net.T, (bs,), device=DEV)
        ab = net.ab[tt].view(-1, 1, 1)
        xt = ab.sqrt() * y + (1 - ab).sqrt() * torch.randn_like(y)
        loss = F.smooth_l1_loss(net.x0(xt, tt, tok), y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        if it % 1000 == 0 or it == iters - 1:
            log(f'diffplanner it {it} loss {loss.item():.4f}')
    torch.save(net.state_dict(), MOD / 'diffplanner.pth')


def _chunk_pool(D, n, Tmax):
    Ne = D['obs'].shape[0]
    e = torch.randint(0, Ne, (n,)); t = torch.randint(0, Tmax, (n,))
    return act_norm(D['ulab'][e[:, None], t[:, None] + CH_STRIDE * torch.arange(CH_H)[None]].to(DEV)).flatten(1)


def train_bridgedrive(D, iters=12000, bs=128, K=20):
    T = D['obs'].shape[1]; Tmax = T - CH_STRIDE * (CH_H - 1) - 1
    net = BridgeDriveNet(K=K).to(DEV)
    net.anchors.copy_(torch.load(MOD / 'diffdrive.pth')['anchors'])          # same k-means vocabulary as DiffusionDrive
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=iters)
    for it in range(iters):
        o, eg, y = chunk_batch(D, bs, Tmax)
        tok = net.cond(o, eg)
        pos = ((net.anchors[None] - y[:, None]) ** 2).flatten(2).sum(-1).argmin(1)
        t = torch.rand(bs, device=DEV) ** 0.3                                      # concentrated toward the anchor end
        a = net.anchors[None].expand(bs, -1, -1, -1)
        xt = net.bridge(y[:, None].expand_as(a), a, t)                         # bridge from every anchor
        yh, sc = net.denoise(xt, t, tok)
        reg = (yh[torch.arange(bs), pos] - y).abs().mean()
        cls = F.cross_entropy(sc, pos)
        loss = reg + 0.5 * cls
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        if it % 1000 == 0 or it == iters - 1:
            log(f'bridgedrive it {it} loss {loss.item():.4f} reg {reg.item():.4f} cls {cls.item():.4f}')
    torch.save(net.state_dict(), MOD / 'bridgedrive.pth')


def train_guideflow(D, iters=12000, bs=128, N=16, pmask=0.2):
    T = D['obs'].shape[1]; Tmax = T - CH_STRIDE * (CH_H - 1) - 1
    net = GuideFlowNet(N=N).to(DEV)
    Y = _chunk_pool(D, 40000, Tmax)                                            # farthest point sampling vocabulary
    idx = [int(torch.randint(0, Y.shape[0], (1,)))]; dmin = torch.cdist(Y, Y[idx]).squeeze(1)
    for _ in range(N - 1):
        idx.append(int(dmin.argmax())); dmin = torch.minimum(dmin, torch.cdist(Y, Y[idx[-1:]]).squeeze(1))
    net.anchors.copy_(Y[idx].view(N, CH_H, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=iters)
    for it in range(iters):
        o, eg, y = chunk_batch(D, bs, Tmax)
        tok = net.cond(o, eg)
        pos = ((net.anchors[None] - y[:, None]) ** 2).flatten(2).sum(-1).argmin(1)
        anc = net.anchors[pos]
        rew = ((act_denorm(y)[..., 0].mean(1) - VEH_AMIN_REW) / (VEH_AMAX_REW - VEH_AMIN_REW)).clamp(0, 1)   # progress reward
        x0 = torch.randn_like(y); t = torch.rand(bs, device=DEV)
        xt = (1 - t)[:, None, None] * x0 + t[:, None, None] * y
        v = net.v(xt, t, tok, anc, rew)
        m = (torch.rand(bs, device=DEV) < pmask)[:, None, None]
        vu = net.v(xt, t, tok)
        loss = (torch.where(m, vu, v) - (y - x0)).pow(2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step()
        if it % 1000 == 0 or it == iters - 1:
            log(f'guideflow it {it} loss {loss.item():.4f}')
    torch.save(net.state_dict(), MOD / 'guideflow.pth')


VEH_AMIN_REW, VEH_AMAX_REW = -3.0, 2.0


def nominal_acc(S, U):
    from hira.env import DrivingEnv
    class _E: pass
    e = _E()
    one = torch.ones(S.shape[0], device=S.device)
    d, _ = DrivingEnv.ego_derivs(e, S, U[:, 0], U[:, 1], VEH['mu0'] * one, one, 0.25 * one)
    return d[:, 3:6]


def train_basis(DD, iters=5000):
    """DAIML-style: per-episode least-squares head on an adaptation split, loss on query split."""
    d = DD['diverse']
    S = d['S'].to(DEV); U = d['U'].to(DEV); A = d['ACC'].to(DEV)
    Ne, T = S.shape[:2]
    res = (A.flatten(0, 1) - nominal_acc(S.flatten(0, 1), U.flatten(0, 1))).view(Ne, T, 3)
    Z = torch.stack([S[..., 3], S[..., 4], S[..., 5], S[..., 6], S[..., 7], U[..., 0], U[..., 1]], -1)
    bas = Basis().to(DEV)
    opt = torch.optim.AdamW(bas.parameters(), lr=1e-3)
    for it in range(iters):
        e = torch.randint(0, Ne, (32,), device=DEV); t0 = torch.randint(0, T - 120, (32,), device=DEV)
        idx = t0[:, None] + torch.arange(120, device=DEV)[None]
        z = Z[e[:, None], idx]; r = res[e[:, None], idx]
        ph = bas(z)                                  # 32,120,9
        pa, pq = ph[:, :60], ph[:, 60:]; ra, rq = r[:, :60], r[:, 60:]
        Aa = pa.transpose(1, 2) @ pa + 0.1 * torch.eye(ph.shape[-1], device=DEV)
        W = torch.linalg.solve(Aa, pa.transpose(1, 2) @ ra)
        loss = ((pq @ W - rq) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 1000 == 0 or it == iters - 1:
            log(f'basis it {it} loss {loss.item():.5f} raw {rq.pow(2).mean().item():.5f}')
    torch.save(bas.state_dict(), MOD / 'basis.pth')


if __name__ == '__main__':
    # usage: python scripts/train.py [all|data|models|enc|trans|wm|basis|diffdrive|diffplanner|bridgedrive|guideflow]
    seed_all(0)
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    t0 = time.time()
    if stage in ('all', 'data'):
        D = collect()
        torch.save(D, MOD / 'demo_data.pt')
        DD = dyn_dataset()
        torch.save(DD, MOD / 'dyn_data.pt')
    if stage != 'data':
        D = torch.load(MOD / 'demo_data.pt')
        DD = torch.load(MOD / 'dyn_data.pt') if stage in ('all', 'models', 'basis') else None
        if stage in ('all', 'models', 'enc'):
            train_encoder(D)          # L1 field encoder            -> enc.pth
        if stage in ('all', 'models', 'trans'):
            train_transport(D)        # L2 transport residual       -> transport.pth
        if stage in ('all', 'models', 'wm'):
            train_wm(D)               # TD-MPC2 latent world model  -> tdmpc2_wm.pth
        if stage in ('all', 'models', 'basis'):
            train_basis(DD)           # Neural-Fly basis network    -> basis.pth
        if stage in ('all', 'models', 'diffdrive'):
            train_diffdrive(D)        # DiffusionDrive              -> diffdrive.pth
        if stage in ('all', 'models', 'diffplanner'):
            train_diffplanner(D)      # Diffusion Planner           -> diffplanner.pth
        if stage in ('all', 'models', 'bridgedrive'):
            train_bridgedrive(D)      # BridgeDrive (needs diffdrive.pth anchors) -> bridgedrive.pth
        if stage in ('all', 'models', 'guideflow'):
            train_guideflow(D)        # GuideFlow                   -> guideflow.pth
    log(f'stage {stage} done in {time.time()-t0:.0f}s')
