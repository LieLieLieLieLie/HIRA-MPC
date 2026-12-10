"""Comparison controllers. Each reproduces the core mechanism of a representative recent
method family inside the common perception/actuation interface of the benchmark."""
import math, time
import torch
import torch.nn.functional as F
from .common import *
from .env import DrivingEnv
from .models import *
from .ctrl_common import *

Vv = VEH


def nominal_derivs(S, a, d, mu, mass, tau):
    class _E: pass
    return DrivingEnv.ego_derivs(_E(), S, a, d, mu, mass, tau)[0]


# =================================================================== MPPI monolithic MPC family
class MPPIMPC:
    """single-layer sampling-based nonlinear MPC on the object list (radar + camera tracker)."""
    name = 'MPPI'

    def __init__(self, B, Ns=256, H=30, lam=0.6, sig=(1.3, 0.035), w=None):
        self.B, self.Ns, self.H, self.lam = B, Ns, H, lam
        self.sig = torch.tensor(sig, device=DEV)
        self.U = torch.zeros(B, H, 2, device=DEV)
        self.tr = Tracker(B)
        self.w = dict(v=0.15, lane=1.5, lc=0.4, psi=4.0, road=40.0, obs=60.0, coll=2000.0, u=0.01, du=8.0, ddu=600.0)
        self.w.update(w or {})
        self.k = 0
        self.arx = ARX(B); self.lat = LatAdapt(B, enable=False)
        self.margin = torch.zeros(B, device=DEV)
        self.timing = []
        self.resid = []

    # hooks ---------------------------------------------------------------
    def params(self, B):
        one = torch.ones(B, device=DEV)
        return Vv['mu0'] * one, one, 0.25 * one

    def residual(self, S, U):
        return None

    def update_model(self, xs, imu, u_prev):
        pass

    def extra_cost(self, Sseq, hseq):
        return 0.0

    def rollout(self, x0, Us):
        B, Ns, H = Us.shape[:3]
        S = x0[:, None].expand(B, Ns, 8).reshape(B * Ns, 8).clone()
        mu, mass, tau = self.params(B)
        mu = mu[:, None].expand(B, Ns).reshape(-1); mass = mass[:, None].expand(B, Ns).reshape(-1)
        tau = tau[:, None].expand(B, Ns).reshape(-1)
        out = []
        for h in range(H):
            u = Us[:, :, h].reshape(B * Ns, 2)
            d = nominal_derivs(S, u[:, 0], u[:, 1], mu, mass, tau)
            r = self.residual(S, u)
            if r is not None:
                d = d.clone(); d[:, 3:6] = d[:, 3:6] + r
            S = S + DT * d
            S[:, 3] = S[:, 3].clamp(min=0)
            out.append(S.view(B, Ns, 8))
        return torch.stack(out, 2)       # B,Ns,H,8

    def cost(self, Sq, Us, vt, yt, T):
        w = self.w; B, Ns, H = Sq.shape[:3]
        x, y, psi, vx = Sq[..., 0], Sq[..., 1], Sq[..., 2], Sq[..., 3]
        c = w['v'] * (vx - vt[:, None, None]) ** 2
        lane_c = torch.tensor(LANE_C, device=DEV)
        dl = (y[..., None] - lane_c).abs().amin(-1)
        has = torch.isfinite(yt)[:, None, None]
        c = c + torch.where(has, w['lane'] * (y - torch.nan_to_num(yt)[:, None, None]) ** 2, w['lc'] * dl ** 2)
        c = c + w['psi'] * psi ** 2 + w.get('slip', 2.0) * (Sq[..., 4] ** 2 + 4.0 * Sq[..., 5] ** 2)
        c = c + w['road'] * torch.exp(((y.abs() + 0.5 * EGO_W) - ROAD_HALF) / 0.25)
        # obstacles (CV prediction of tracks)
        tt = DT * torch.arange(1, H + 1, device=DEV)
        ox = T[:, None, :, 0, None] + T[:, None, :, 2, None] * tt      # B,1,M,H
        oy = T[:, None, :, 1, None] + T[:, None, :, 3, None] * tt
        val = T[:, None, :, 5, None] > 0.5
        mg = self.margin[:, None, None, None]
        ddx = (x[:, :, None] - ox) / (4.6 + 0.6 + mg); ddy = (y[:, :, None] - oy) / (1.9 + 0.5 + 0.5 * mg)
        dd = torch.sqrt(ddx ** 2 + ddy ** 2)
        oc = torch.where(val, w['obs'] * torch.exp(-3.0 * (dd - 1.0)).clamp(max=20) + w['coll'] * (dd < 1.0).float(), torch.zeros_like(dd))
        c = c + oc.sum(2)
        hseq = (dd - 1.0).masked_fill(~val, 10.0).amin(2)                 # B,Ns,H barrier
        c = c.sum(-1)
        c = c + self.extra_cost(Sq, hseq)
        du = torch.diff(torch.cat([self.u_prev[:, None, None].expand(B, Ns, 1, 2), Us], 2), dim=2)
        c = c + w['u'] * (Us[..., 0] ** 2).sum(-1) + w['du'] * (du[..., 0] ** 2).sum(-1) + w['ddu'] * (du[..., 1] ** 2).sum(-1)
        return c

    @torch.no_grad()
    def act(self, obs, rlist, xs, imu, vt, yt, env):
        B = self.B
        if self.k == 0:
            self.u_prev = torch.zeros(B, 2, device=DEV)
        camdet = camera_detections(obs[:, 0])
        T = self.tr.step(xs[:, 0], rlist, camdet)
        self.update_model(xs, imu, self.u_prev)
        self.U = torch.cat([self.U[:, 1:], self.U[:, -1:]], 1)
        # temporally correlated exploration noise (linear interpolation of 6 knots), standard for
        # smooth MPPI; white noise would be dominated by the input-rate penalty
        nk = 6
        kn = torch.randn(B, self.Ns, nk, 2, device=DEV) * self.sig
        eps = F.interpolate(kn.permute(0, 1, 3, 2).reshape(B * self.Ns, 2, nk), size=self.H, mode='linear',
                            align_corners=True).reshape(B, self.Ns, 2, self.H).permute(0, 1, 3, 2)
        eps[:, 0] = 0
        eps[:, 1] = -self.U          # include the zero (coast / straight) sequence
        Us = self.U[:, None] + eps
        Us[..., 0] = Us[..., 0].clamp(Vv['amin'], Vv['amax']); Us[..., 1] = Us[..., 1].clamp(-Vv['dmax'], Vv['dmax'])
        Sq = self.rollout(xs, Us)
        c = self.cost(Sq, Us, vt, yt, T)
        c = c - c.amin(1, keepdim=True)
        wgt = torch.softmax(-c / self.lam, 1)
        self.U = (wgt[..., None, None] * Us).sum(1)
        u = self.U[:, 0].clone()
        self.u_prev = u
        self.arx.push(u[:, 0], imu[:, 0], xs[:, 3])
        self.k += 1
        return u


class DCBFMPC(MPPIMPC):
    """Zeng et al. (ACC 2021): MPC with discrete-time CBF constraints h_{k+1} >= (1-gamma) h_k."""
    name = 'DCBF-MPC'

    def extra_cost(self, Sq, hseq):
        g = 0.3
        hz = torch.cat([hseq[..., :1], hseq], -1)
        viol = ((1 - g) * hz[..., :-1] - hz[..., 1:]).clamp(min=0)
        return 400.0 * viol.sum(-1)


class RAMPC(MPPIMPC):
    """Koehler et al. (IJRNC 2021): robust adaptive MPC with online parameter estimation and
    uncertainty-dependent constraint tightening."""
    name = 'RAMPC'

    def __init__(self, B, **kw):
        super().__init__(B, **kw)
        self.lat = LatAdapt(B, enable=True)

    def update_model(self, xs, imu, u_prev):
        pred_a = (self.arx.phi_prev * self.arx.th).sum(1) if self.arx.phi_prev is not None else torch.zeros(self.B, device=DEV)
        mu0 = self.lat.mu(self.arx.dc_gain())
        self.arx.update(imu[:, 0], xs[:, 3], imu[:, 0].abs() < 0.7 * mu0 * G)
        self.lat.update(xs, imu, self.arx.dc_gain(), pred_a, torch.ones(self.B, dtype=torch.bool, device=DEV))
        self.margin = 1.5 * torch.sqrt(torch.diagonal(self.arx.P, dim1=1, dim2=2).sum(1)) + 2.0 * torch.sqrt(self.lat.P)

    def params(self, B):
        g = self.arx.dc_gain()
        return self.lat.mu(g), 1.0 / g, self.arx.tau()


class NeuralFly(MPPIMPC):
    """O'Connell et al. (Sci. Robot. 2022): DAIML-learned basis + online adaptation of the last layer."""
    name = 'Neural-Fly'

    def __init__(self, B, **kw):
        super().__init__(B, **kw)
        self.bas = Basis().to(DEV); self.bas.load_state_dict(torch.load(MOD / 'basis.pth')); self.bas.eval()
        self.W = torch.zeros(B, 9, 3, device=DEV)
        self.P = 0.5 * torch.eye(9, device=DEV)[None].repeat(B, 1, 1)
        self.prev = None

    def residual(self, S, U):
        z = torch.stack([S[:, 3], S[:, 4], S[:, 5], S[:, 6], S[:, 7], U[:, 0], U[:, 1]], 1)
        ph = self.bas(z)
        Ns = S.shape[0] // self.B
        W = self.W[:, None].expand(self.B, Ns, 9, 3).reshape(-1, 9, 3)
        return (ph[:, None] @ W)[:, 0]

    def update_model(self, xs, imu, u_prev):
        if self.prev is not None:
            S0, u0 = self.prev
            one = torch.ones(self.B, device=DEV)
            nom = nominal_derivs(S0, u0[:, 0], u0[:, 1], Vv['mu0'] * one, one, 0.25 * one)[:, 3:6]
            y = imu - nom
            z = torch.stack([S0[:, 3], S0[:, 4], S0[:, 5], S0[:, 6], S0[:, 7], u0[:, 0], u0[:, 1]], 1)
            ph = self.bas(z)[..., None]                       # B,9,1
            e = y - (ph.transpose(1, 2) @ self.W)[:, 0]
            Pp = self.P @ ph
            den = 0.995 + (ph.transpose(1, 2) @ Pp)[:, 0, 0]
            K = Pp / den[:, None, None]
            self.W = self.W + K @ e[:, None] - 0.0005 * self.W
            self.P = ((self.P - K @ Pp.transpose(1, 2)) / 0.995).clamp(-2, 2)
            self.resid.append(e.abs().sum(1).cpu())
        self.prev = (xs.clone(), self.u_prev.clone())


# =================================================================== risk-field planner (DRF)
class DRFPlanner:
    """Kolekar et al. (Nat. Commun. 2020) driver risk field from the object list + sampling planner,
    pure-pursuit steering and PI speed tracking (non-adaptive)."""
    name = 'DRF'

    def __init__(self, B):
        self.B = B; self.tr = Tracker(B); self.k = 0; self.pl = None; self.ie = torch.zeros(B, device=DEV)

    @torch.no_grad()
    def act(self, obs, rlist, xs, imu, vt, yt, env):
        B = self.B
        T = self.tr.step(xs[:, 0], rlist, camera_detections(obs[:, 0]))
        if self.k % 4 == 0 or self.pl is None:
            seq = []
            for h in range(PH + 1):
                R, _ = field_from_tracks(T, xs[:, 0], t_ahead=h * PDT)
                seq.append(combine(R, B))
            Rseq = torch.stack(seq, 1)
            self.pl = plan(Rseq, xs[:, 1], xs[:, 3], vt, yt, torch.full((B,), Vv['mu0'], device=DEV),
                           self.pl['yf'] if self.pl else None, w=dict(risk=18.0))
            self.pl_t = env.t; self.pl_x = xs[:, 0].clone()
        tq = (env.t - self.pl_t) + torch.tensor([[1.0]], device=DEV).expand(B, 1) * max(0.8, 1.0)
        xr, yr, vr = interp_plan(self.pl, tq)
        dx = (xr[:, 0] + self.pl_x - xs[:, 0]).clamp(min=3.0); dy = yr[:, 0] - xs[:, 1]
        alpha = torch.atan2(dy, dx) - xs[:, 2]
        Ld = torch.sqrt(dx ** 2 + dy ** 2)
        delta = torch.atan(2 * 2.6 * torch.sin(alpha) / Ld)
        tq2 = (env.t - self.pl_t) + 0.3 + torch.zeros(B, 1, device=DEV)
        _, _, v2 = interp_plan(self.pl, tq2)
        e = v2[:, 0] - xs[:, 3]
        self.ie = (self.ie + e * DT).clamp(-3, 3)
        a = 1.2 * e + 0.3 * self.ie
        self.k += 1
        return torch.stack([a, delta], 1)


# =================================================================== learned policies
class TDMPC2:
    """Hansen et al. (ICLR 2024): implicit latent world model with MPPI planning and terminal value."""
    name = 'TD-MPC2'

    def __init__(self, B, Ns=256, H=8):
        self.B, self.Ns, self.H = B, Ns, H
        self.wm = LatentWM().to(DEV); self.wm.load_state_dict(torch.load(MOD / 'tdmpc2_wm.pth')); self.wm.eval()
        self.mean = torch.zeros(B, H, 2, device=DEV); self.k = 0; self.u = torch.zeros(B, 2, device=DEV)
        self.zpred = None; self.resid = []
        self.fault_dyn = False; self.iters = 3; self.temp = 0.5; self.nsd = 0.3

    @torch.no_grad()
    def act(self, obs, rlist, xs, imu, vt, yt, env):
        B, Ns, H = self.B, self.Ns, self.H
        if self.k % 2 == 0:
            z = self.wm.encode(obs, ego_feat(xs, vt, yt))
            if self.zpred is not None:
                self.resid.append((z - self.zpred).pow(2).mean(1).cpu())
            v_ = (vt / 20.0)[:, None]
            # policy-prior trajectory in latent space (TD-MPC2 warm start)
            sc = torch.tensor([2.0, 6.0], device=DEV)
            zp = z; Api = []
            for h in range(H):
                ap = (self.wm.pi(torch.cat([zp, v_], -1)) / sc).clamp(-1.6, 1.0)
                Api.append(ap); zp, _ = self.wm.step(zp, ap, v_)
            Api = torch.stack(Api, 1)
            self.mean = 0.5 * torch.cat([self.mean[:, 1:], self.mean[:, -1:]], 1) + 0.5 * Api
            nsd = self.nsd * torch.tensor([0.35, 0.12], device=DEV)
            for it in range(self.iters):
                A = (self.mean[:, None] + nsd * (0.6 ** it) * torch.randn(B, Ns, H, 2, device=DEV)).clamp(-1.6, 1.0)
                A[:, :32] = Api[:, None] + 0.05 * torch.randn(B, 32, H, 2, device=DEV)
                A[:, 0] = Api
                A[..., 1] = A[..., 1].clamp(-1.5, 1.5)
                zz = z[:, None].expand(B, Ns, z.shape[-1]).reshape(B * Ns, -1)
                vv = v_[:, None].expand(B, Ns, 1).reshape(B * Ns, 1)
                C = torch.zeros(B * Ns, device=DEV)
                for h in range(H):
                    zz, ch = self.wm.step(zz, A[:, :, h].reshape(B * Ns, 2), vv)
                    if self.fault_dyn and env.t >= env.s.t_fault[0].item():
                        zz = zz + 0.5 * torch.randn_like(zz)
                    C = C + (0.95 ** h) * ch
                C = C + (0.95 ** H) * self.wm.val(torch.cat([zz, vv], -1))[:, 0]
                C = C.view(B, Ns)
                wgt = torch.softmax(-(C - C.amin(1, keepdim=True)) / self.temp, 1)
                self.mean = (wgt[..., None, None] * A).sum(1)
            a0 = self.mean[:, 0]
            self.zpred, _ = self.wm.step(z, a0, v_)
            self.u = torch.stack([a0[:, 0] * 5.0, a0[:, 1] * 0.3], 1)
        self.k += 1
        return self.u.clone()


# =================================================================== diffusion-style sampling MPC (training-free)
class DIALMPC(MPPIMPC):
    """Xue et al. (ICRA 2025), DIAL-MPC: MPPI interpreted as one denoising step and generalised to a multi-step
    diffusion-style annealing; trajectory-wise annealing of the sampling covariance over the iterations and
    action-wise annealing that assigns smaller noise to near-term inputs; warm start by shifting."""
    name = 'DIAL-MPC'

    def __init__(self, B, Nd=4, beta1=0.6, beta2=0.6, temp=0.1, **kw):
        kw.setdefault('Ns', 192)
        super().__init__(B, **kw)
        self.Nd, self.b1, self.b2, self.temp = Nd, beta1, beta2, temp

    def sample_noise(self, scale):
        B, Ns, H = self.B, self.Ns, self.H
        nk = 6
        kn = torch.randn(B, Ns, nk, 2, device=DEV) * self.sig
        eps = F.interpolate(kn.permute(0, 1, 3, 2).reshape(B * Ns, 2, nk), size=H, mode='linear',
                            align_corners=True).reshape(B, Ns, 2, H).permute(0, 1, 3, 2)
        return eps * scale

    @torch.no_grad()
    def act(self, obs, rlist, xs, imu, vt, yt, env):
        B, H = self.B, self.H
        if self.k == 0:
            self.u_prev = torch.zeros(B, 2, device=DEV)
        T = self.tr.step(xs[:, 0], rlist, camera_detections(obs[:, 0]))
        self.update_model(xs, imu, self.u_prev)
        self.U = torch.cat([self.U[:, 1:], self.U[:, -1:]], 1)
        hh = torch.arange(H, device=DEV).float()
        for i in range(self.Nd, 0, -1):
            # sigma_{i,h} = exp(-(N-i)/(beta1 N) - (H-1-h)/(beta2 H)), normalised to sigma at the horizon end
            sc = math.exp(-(self.Nd - i) / (self.b1 * self.Nd)) * torch.exp(-(H - 1 - hh) / (self.b2 * H))
            eps = self.sample_noise(1.8 * sc[None, None, :, None])
            eps[:, 0] = 0
            Us = self.U[:, None] + eps
            Us[..., 0] = Us[..., 0].clamp(Vv['amin'], Vv['amax']); Us[..., 1] = Us[..., 1].clamp(-Vv['dmax'], Vv['dmax'])
            c = self.cost(self.rollout(xs, Us), Us, vt, yt, T)
            cn = (c - c.mean(1, keepdim=True)) / (c.std(1, keepdim=True) + 1e-6)     # normalised reward
            wgt = torch.softmax(-cn / self.temp, 1)
            self.U = (wgt[..., None, None] * Us).sum(1)
        u = self.U[:, 0].clone()
        self.u_prev = u
        self.arx.push(u[:, 0], imu[:, 0], xs[:, 3])
        self.k += 1
        return u


class MBDMPC(MPPIMPC):
    """Pan et al. (NeurIPS 2024), model-based diffusion: the reverse diffusion over the input sequence uses a
    score estimated by Monte Carlo from the known dynamics (Boltzmann-weighted samples around the scaled
    iterate) instead of a learned network; applied in receding horizon with a partially noised warm start."""
    name = 'MBD'

    def __init__(self, B, Nd=6, ab_start=0.5, lam=0.1, **kw):
        kw.setdefault('Ns', 160)
        super().__init__(B, **kw)
        self.Nd, self.lam_d = Nd, lam
        self.abs = torch.linspace(ab_start, 0.98, Nd).tolist() + [1.0]       # alpha-bar from noisy to clean

    @torch.no_grad()
    def act(self, obs, rlist, xs, imu, vt, yt, env):
        B, Ns, H = self.B, self.Ns, self.H
        if self.k == 0:
            self.u_prev = torch.zeros(B, 2, device=DEV)
        T = self.tr.step(xs[:, 0], rlist, camera_detections(obs[:, 0]))
        self.update_model(xs, imu, self.u_prev)
        sg = self.sig
        Y0 = torch.cat([self.U[:, 1:], self.U[:, -1:]], 1) / sg                  # normalised warm start
        ab = self.abs[0]
        Y = math.sqrt(ab) * Y0 + math.sqrt(1 - ab) * torch.randn_like(Y0)
        for i in range(self.Nd):
            ab, abn = self.abs[i], self.abs[i + 1]
            # Monte-Carlo samples of Y0 | Y_i ~ N(Y_i / sqrt(ab), (1-ab)/ab I)
            nk = 6
            kn = torch.randn(B, Ns, nk, 2, device=DEV)
            eps = F.interpolate(kn.permute(0, 1, 3, 2).reshape(B * Ns, 2, nk), size=H, mode='linear',
                                align_corners=True).reshape(B, Ns, 2, H).permute(0, 1, 3, 2)
            Ys = Y[:, None] / math.sqrt(ab) + math.sqrt((1 - ab) / ab) * eps
            Ys[:, 0] = Y / math.sqrt(ab); Ys[:, 1] = Y0; Ys[:, 2] = 0
            Us = Ys * sg
            Us[..., 0] = Us[..., 0].clamp(Vv['amin'], Vv['amax']); Us[..., 1] = Us[..., 1].clamp(-Vv['dmax'], Vv['dmax'])
            c = self.cost(self.rollout(xs, Us), Us, vt, yt, T)
            cn = (c - c.mean(1, keepdim=True)) / (c.std(1, keepdim=True) + 1e-6)
            wgt = torch.softmax(-cn / self.lam_d, 1)
            Yhat = (wgt[..., None, None] * Us).sum(1) / sg                         # score-based estimate of Y0
            if abn >= 1.0:
                Y = Yhat
            else:                                                                  # deterministic reverse step
                e_hat = (Y - math.sqrt(ab) * Yhat) / math.sqrt(1 - ab)
                Y = math.sqrt(abn) * Yhat + math.sqrt(1 - abn) * e_hat
        self.U = Y * sg
        u = self.U[:, 0].clone()
        self.u_prev = u
        self.arx.push(u[:, 0], imu[:, 0], xs[:, 3])
        self.k += 1
        return u


# =================================================================== diffusion policies (imitation-trained)
class DiffusionDrive:
    """Liao et al. (CVPR 2025): truncated anchored diffusion policy, frozen at deployment."""
    name = 'DiffusionDrive'

    def __init__(self, B):
        self.B = B
        self.net = DiffusionDriveNet().to(DEV); self.net.load_state_dict(torch.load(MOD / 'diffdrive.pth')); self.net.eval()
        self.k = 0; self.u = None

    @torch.no_grad()
    def act(self, obs, rlist, xs, imu, vt, yt, env):
        if self.k % CH_STRIDE == 0 or self.u is None:
            y, _, _ = self.net.sample(obs, ego_feat(xs, vt, yt), steps=2)
            self.chunk = act_denorm(y)
        u = self.chunk[:, 0].clone()
        u[:, 0] = u[:, 0].clamp(Vv['amin'], Vv['amax']); u[:, 1] = u[:, 1].clamp(-Vv['dmax'], Vv['dmax'])
        self.u = u; self.k += 1
        return u


class _GuidanceEnergy(MPPIMPC):
    """MPPI cost on a differentiable (out-of-place) nominal rollout, used as guidance energy."""

    def rollout(self, x0, Us):
        B, Ns, H = Us.shape[:3]
        S = x0[:, None].expand(B, Ns, 8).reshape(B * Ns, 8)
        mu, mass, tau = self.params(B)
        mu = mu[:, None].expand(B, Ns).reshape(-1); mass = mass[:, None].expand(B, Ns).reshape(-1)
        tau = tau[:, None].expand(B, Ns).reshape(-1)
        out = []
        for h in range(H):
            u = Us[:, :, h].reshape(B * Ns, 2)
            d = nominal_derivs(S, u[:, 0], u[:, 1], mu, mass, tau)
            S = S + DT * d
            S = torch.cat([S[:, :3], S[:, 3:4].clamp(min=0), S[:, 4:]], 1)
            out.append(S.view(B, Ns, 8))
        return torch.stack(out, 2)


class DiffusionPlanner:
    """Zheng et al. (ICLR 2025): DiT diffusion planner with training-free classifier guidance. The guidance
    energy (collision proximity to tracked objects, road boundary, lane keeping, comfort) is evaluated on a
    nominal-model rollout of the denoised input sequence and its gradient steers each DDIM step."""
    name = 'Diffusion Planner'

    def __init__(self, B, Ns=8, steps=5, wg=0.4):
        self.B, self.Ns, self.steps, self.wg = B, Ns, steps, wg
        self.net = DiffusionPlannerNet().to(DEV); self.net.load_state_dict(torch.load(MOD / 'diffplanner.pth')); self.net.eval()
        self.energy = _GuidanceEnergy(B * Ns, Ns=1, H=CH_H * CH_STRIDE)
        self.tr = Tracker(B)
        self.k = 0; self.u = None; self.u_prev = torch.zeros(B, 2, device=DEV)

    def guide_energy(self, y, xs, vt, yt, T):
        B, Ns = self.B, self.Ns
        U = act_denorm(y).repeat_interleave(CH_STRIDE, 1)                        # B*Ns, 16, 2
        x0 = xs.repeat_interleave(Ns, 0)
        Sq = self.energy.rollout(x0, U[:, None])
        self.energy.u_prev = self.u_prev.repeat_interleave(Ns, 0)
        return self.energy.cost(Sq, U[:, None], vt.repeat_interleave(Ns, 0), yt.repeat_interleave(Ns, 0),
                                T.repeat_interleave(Ns, 0))[:, 0]

    def act(self, obs, rlist, xs, imu, vt, yt, env):
        B, Ns = self.B, self.Ns
        T = self.tr.step(xs[:, 0], rlist, camera_detections(obs[:, 0]))
        if self.k % CH_STRIDE == 0 or self.u is None:
            with torch.no_grad():
                tok = self.net.cond(obs, ego_feat(xs, vt, yt)).repeat_interleave(Ns, 0)
            ts = torch.linspace(self.net.T - 1, 0, self.steps + 1).long().tolist()
            x = torch.randn(B * Ns, CH_H, 2, device=DEV)
            for i in range(self.steps):
                t = torch.full((B * Ns,), ts[i], device=DEV, dtype=torch.long)
                with torch.no_grad():
                    x0 = self.net.x0(x, t, tok)
                with torch.enable_grad():                                         # classifier guidance on x0
                    xg = x0.detach().requires_grad_(True)
                    E = self.guide_energy(xg, xs, vt, yt, T)
                    g, = torch.autograd.grad(E.sum(), xg)
                x0 = (x0 - self.wg * g / (g.flatten(1).norm(dim=1)[:, None, None] + 1e-6)).detach()
                ab = self.net.ab[ts[i]]
                abn = self.net.ab[ts[i + 1]] if i < self.steps - 1 else torch.tensor(1.0, device=DEV)
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
                x = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
            with torch.no_grad():
                E = self.guide_energy(x, xs, vt, yt, T).view(B, Ns)
            best = E.argmin(1)
            self.chunk = act_denorm(x.view(B, Ns, CH_H, 2)[torch.arange(B), best])
        u = self.chunk[:, 0].clone()
        u[:, 0] = u[:, 0].clamp(Vv['amin'], Vv['amax']); u[:, 1] = u[:, 1].clamp(-Vv['dmax'], Vv['dmax'])
        self.u = u; self.u_prev = u; self.k += 1
        return u


def make_baseline(name, B):
    return {'TD-MPC2': lambda: TDMPC2(B), 'DRF': lambda: DRFPlanner(B),
            'DCBF-MPC': lambda: DCBFMPC(B), 'RAMPC': lambda: RAMPC(B), 'Neural-Fly': lambda: NeuralFly(B),
            'DIAL-MPC': lambda: DIALMPC(B), 'MBD': lambda: MBDMPC(B),
            'DiffusionDrive': lambda: DiffusionDrive(B), 'Diffusion Planner': lambda: DiffusionPlanner(B),
            'BridgeDrive': lambda: BridgeDrive(B), 'GuideFlow': lambda: GuideFlow(B)}[name]()


BD_TS = [1.0, 0.98, 0.9, 0.7, 0.4, 0.0]


class BridgeDrive:
    """Liu et al. (ICLR 2026): anchor-to-plan diffusion bridge policy, frozen at deployment."""
    name = 'BridgeDrive'

    def __init__(self, B):
        self.B = B
        self.net = BridgeDriveNet().to(DEV); self.net.load_state_dict(torch.load(MOD / 'bridgedrive.pth')); self.net.eval()
        self.ts = BD_TS
        self.k = 0; self.u = None

    @torch.no_grad()
    def act(self, obs, rlist, xs, imu, vt, yt, env):
        if self.k % CH_STRIDE == 0 or self.u is None:
            y, _, _ = self.net.sample(obs, ego_feat(xs, vt, yt), ts=self.ts)
            self.chunk = act_denorm(y)
        u = self.chunk[:, 0].clone()
        u[:, 0] = u[:, 0].clamp(Vv['amin'], Vv['amax']); u[:, 1] = u[:, 1].clamp(-Vv['dmax'], Vv['dmax'])
        self.u = u; self.k += 1
        return u


class GuideFlow(DiffusionPlanner):
    """Liu et al. (CVPR 2026): constraint-guided flow matching. One trajectory is generated per plan anchor with
    classifier-free guidance v = (1 - g) v_uncond + g v_cond. Constraints enter the generation in three ways:
    (i) the predicted velocity is corrected toward the velocity of a constraint-satisfying reference x1^c
    (the anchor with the lowest constraint energy), v* = v + lam (v^c - v), v^c = x1^c - x0; (ii) at step k_c the
    flow states whose predicted endpoint violates the constraints more than the reference are reset onto the
    straight path to x1^c; (iii) in the final steps the state is refined by the gradient of the constraint energy
    (collision with tracked objects, road boundary, lane keeping, comfort), which replaces the learned EBM.
    The candidate with the lowest energy is executed."""
    name = 'GuideFlow'

    def __init__(self, B, K=10, g=1.0, lam=0.1, kc=5, eta=0.3, rew=0.5):
        self.B, self.K, self.g, self.lam, self.kc, self.eta, self.rew = B, K, g, lam, kc, eta, rew
        self.net = GuideFlowNet().to(DEV); self.net.load_state_dict(torch.load(MOD / 'guideflow.pth')); self.net.eval()
        self.Ns = self.net.N
        self.energy = _GuidanceEnergy(B * self.Ns, Ns=1, H=CH_H * CH_STRIDE)
        self.tr = Tracker(B)
        self.k = 0; self.u = None; self.u_prev = torch.zeros(B, 2, device=DEV)

    def vel(self, x, t, tok, anc, rew):
        tb = torch.full((x.shape[0],), float(t), device=DEV)
        vc = self.net.v(x, tb, tok, anc, rew); vu = self.net.v(x, tb, tok)
        return (1 - self.g) * vu + self.g * vc

    def act(self, obs, rlist, xs, imu, vt, yt, env):
        B, N = self.B, self.Ns
        T = self.tr.step(xs[:, 0], rlist, camera_detections(obs[:, 0]))
        if self.k % CH_STRIDE == 0 or self.u is None:
            with torch.no_grad():
                tok = self.net.cond(obs, ego_feat(xs, vt, yt)).repeat_interleave(N, 0)
                anc = self.net.anchors[None].expand(B, -1, -1, -1).reshape(B * N, CH_H, 2)
                rew = torch.full((B * N,), self.rew, device=DEV)
                Ea = self.guide_energy(anc, xs, vt, yt, T).view(B, N)
                ref = anc.view(B, N, CH_H, 2)[torch.arange(B), Ea.argmin(1)].repeat_interleave(N, 0)   # x1^c
                x0 = torch.randn(B * N, CH_H, 2, device=DEV); x = x0.clone(); dt = 1.0 / self.K
                for k in range(self.K):
                    t = k * dt
                    v = self.vel(x, t, tok, anc, rew)
                    v = v + self.lam * ((ref - x0) - v)                               # (i) velocity-field constraint
                    if k == self.kc:                                                  # (ii) flow-state constraint
                        x1h = (x + (1 - t) * v).view(B, N, CH_H, 2)                  # predicted endpoints
                        Eh = self.guide_energy(x1h.reshape(B * N, CH_H, 2), xs, vt, yt, T).view(B, N)
                        ref = x1h[torch.arange(B), Eh.argmin(1)].repeat_interleave(N, 0)   # scorer-selected x1^c
                        bad = (Eh > Eh.median(1, keepdim=True).values).reshape(-1)
                        x = torch.where(bad[:, None, None], (1 - t) * x0 + t * ref, x)
                        v = torch.where(bad[:, None, None], ref - x0, v)
                    x = x + dt * v
                    if k >= self.K - 3:                                               # (iii) energy refinement
                        with torch.enable_grad():
                            xg = x.detach().requires_grad_(True)
                            gr, = torch.autograd.grad(self.guide_energy(xg, xs, vt, yt, T).sum(), xg)
                        x = x - self.eta * dt * self.K / 3 * gr / (gr.flatten(1).norm(dim=1)[:, None, None] + 1e-6)
                E = self.guide_energy(x, xs, vt, yt, T).view(B, N)
            self.chunk = act_denorm(x.view(B, N, CH_H, 2)[torch.arange(B), E.argmin(1)])
        u = self.chunk[:, 0].clone()
        u[:, 0] = u[:, 0].clamp(Vv['amin'], Vv['amax']); u[:, 1] = u[:, 1].clamp(-Vv['dmax'], Vv['dmax'])
        self.u = u; self.u_prev = u; self.k += 1
        return u

