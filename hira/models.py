"""Neural modules: interpretable risk-field encoder (L1) with test-time calibration
parameters, physics-informed transport residual (L2), and learned components used by
comparison methods (latent world model, meta-learned basis, diffusion / bridge / flow planners)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import *


def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.SiLU())


class FieldEncoder(nn.Module):
    """L1: multimodal BEV -> physically interpretable object risk field + velocity field.
    Test-time calibration parameters: range-aware input gain (g0,g1) and offset b per channel."""

    def __init__(self, cin=6, w=32):
        super().__init__()
        self.e1 = nn.Sequential(cbr(cin, w), cbr(w, w))
        self.e2 = nn.Sequential(cbr(w, 2 * w, 2), cbr(2 * w, 2 * w))
        self.e3 = nn.Sequential(cbr(2 * w, 3 * w, 2), cbr(3 * w, 3 * w))
        self.d2 = nn.Sequential(cbr(3 * w + 2 * w, 2 * w), cbr(2 * w, 2 * w))
        self.d1 = nn.Sequential(cbr(2 * w + w, w), cbr(w, w))
        self.head = nn.Conv2d(w, 3, 1)
        self.tta_g0 = nn.Parameter(torch.zeros(cin))
        self.tta_g1 = nn.Parameter(torch.zeros(cin))
        self.tta_b = nn.Parameter(torch.zeros(cin))
        self.register_buffer('xr', (XC / 80.0).view(1, 1, GX, 1))

    def tta_params(self):
        return [self.tta_g0, self.tta_g1, self.tta_b]

    def reset_tta(self):
        for p in self.tta_params():
            p.data.zero_()

    def forward(self, obs, g0=None, g1=None, b=None):
        if g0 is None:
            g0, g1, b = self.tta_g0, self.tta_g1, self.tta_b
        g0 = g0.view(-1, obs.shape[1], 1, 1) if g0.dim() == 2 else g0.view(1, -1, 1, 1)
        g1 = g1.view(-1, obs.shape[1], 1, 1) if g1.dim() == 2 else g1.view(1, -1, 1, 1)
        b = b.view(-1, obs.shape[1], 1, 1) if b.dim() == 2 else b.view(1, -1, 1, 1)
        x = obs * torch.exp(g0 + g1 * self.xr.clamp(min=0)) + b
        h1 = self.e1(x); h2 = self.e2(h1); h3 = self.e3(h2)
        u2 = F.interpolate(h3, size=h2.shape[-2:], mode='nearest')
        u2 = self.d2(torch.cat([u2, h2], 1))
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode='nearest')
        u1 = self.d1(torch.cat([u1, h1], 1))
        out = self.head(u1)
        R = torch.sigmoid(out[:, 0])
        Vf = torch.stack([out[:, 1] * 20.0, out[:, 2] * 5.0], 1)
        return R, Vf, out[:, 0]


class TransportResidual(nn.Module):
    """L2 learned correction on top of the semi-Lagrangian (forward-splat) transport."""

    def __init__(self, w=24):
        super().__init__()
        self.net = nn.Sequential(cbr(5, w), cbr(w, w), nn.Conv2d(w, 1, 3, 1, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, Rs, R0, Vf, h):
        hh = torch.full_like(Rs, float(h) / 12.0)
        x = torch.stack([Rs, R0, Vf[:, 0] / 20.0, Vf[:, 1] / 5.0, hh], 1)
        d = self.net(x)[:, 0]
        lg = torch.logit(Rs.clamp(1e-4, 1 - 1e-4))
        return torch.sigmoid(lg + d)


LAT_TC = 1.0


def splat(R, Vf, tau):
    """Forward semi-Lagrangian transport of field R by velocity field Vf over tau seconds
    in a frame fixed at the current grid (bilinear scatter, mass-preserving then clamped)."""
    B = R.shape[0]
    ix = torch.arange(GX, device=R.device).float()[None, :, None].expand(B, GX, GY)
    iy = torch.arange(GY, device=R.device).float()[None, None, :].expand(B, GX, GY)
    nx = ix + Vf[:, 0] * tau / DXC
    # lane-change kinematic prior: lateral motion saturates (first-order, time constant LAT_TC)
    ny = iy + Vf[:, 1] * (LAT_TC * (1 - math.exp(-tau / LAT_TC)) if LAT_TC > 0 else tau) / DYC
    x0 = torch.floor(nx); y0 = torch.floor(ny)
    out = torch.zeros(B, GX * GY, device=R.device)
    for ddx in (0, 1):
        for ddy in (0, 1):
            xi = x0 + ddx; yi = y0 + ddy
            w = (1 - (nx - xi).abs()) * (1 - (ny - yi).abs())
            ok = (xi >= 0) & (xi < GX) & (yi >= 0) & (yi < GY)
            idx = (xi.clamp(0, GX - 1) * GY + yi.clamp(0, GY - 1)).long().view(B, -1)
            out.scatter_add_(1, idx, (R * w * ok.float()).view(B, -1))
    return out.view(B, GX, GY).clamp(0, 1)


# ---------------------------------------------------------------- comparison models
NE = 9


def ego_feat(x, vt, yt):
    """proprioceptive feature vector shared by the learned baselines (state [x,y,psi,vx,vy,r,a,delta])."""
    has = torch.isfinite(yt)
    dy = torch.where(has, torch.nan_to_num(yt) - x[:, 1], torch.zeros_like(x[:, 1]))
    return torch.stack([x[:, 1] / 3.6, x[:, 2] / 0.2, vt / 20.0, x[:, 3] / 20.0, x[:, 4] / 2.0, x[:, 5] / 0.5,
                        x[:, 7] / 0.3, dy / 3.6, has.float()], 1)


class ObsEncoder(nn.Module):
    """black-box CNN encoder used by the TD-MPC2 baseline."""

    def __init__(self, cin=6, z=96):
        super().__init__()
        self.c = nn.Sequential(cbr(cin, 32, 2), cbr(32, 48, 2), cbr(48, 64, 2), cbr(64, 64, 2))  # 4x2
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 2, 256), nn.SiLU(), nn.Linear(256, z))

    def forward(self, obs):
        return self.fc(self.c(obs))


def mlp(i, o, h=256, n=2):
    L = []; d = i
    for _ in range(n):
        L += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]; d = h
    L += [nn.Linear(d, o)]
    return nn.Sequential(*L)


class LatentWM(nn.Module):
    """TD-MPC2-style implicit latent world model: encoder, latent dynamics, cost & value heads."""

    def __init__(self, z=96):
        super().__init__()
        self.enc = ObsEncoder(z=z)
        self.prop = mlp(NE, z, 128, 1)          # proprioceptive (ego) embedding
        self.dyn = mlp(z + 2 + 1, z)
        self.cost = mlp(z + 2 + 1, 1)
        self.val = mlp(z + 1, 1)
        self.pi = mlp(z + 1, 2)                 # policy prior (TD-MPC2)
        self.z = z

    def encode(self, obs, e):
        zz = self.enc(obs) + self.prop(e)
        return zz / (zz.norm(dim=-1, keepdim=True) / math.sqrt(self.z) + 1e-6)   # SimNorm-like

    def step(self, z, a, vt):
        x = torch.cat([z, a, vt], -1)
        zn = z + self.dyn(x)
        zn = zn / (zn.norm(dim=-1, keepdim=True) / math.sqrt(self.z) + 1e-6)
        return zn, self.cost(x)[..., 0]


class Basis(nn.Module):
    """Neural-Fly-style learned basis phi(z) for residual accelerations (DAIML-trained)."""

    def __init__(self, nin=7, nb=8):
        super().__init__()
        self.net = mlp(nin, nb, 96, 2)
        self.register_buffer('sc', torch.tensor([20.0, 2.0, 0.5, 5.0, 0.3, 5.0, 0.3]))

    def forward(self, z):
        return torch.cat([torch.tanh(self.net(z / self.sc)), torch.ones_like(z[..., :1])], -1)


# ---------------------------------------------------------------- diffusion-based comparison policies (2024-2025)
CH_H = 8                 # action-chunk length (0.1 s spacing -> 0.8 s)
CH_STRIDE = 2            # simulation steps between chunk knots
ACT_SC = (2.5, 0.05)     # per-channel normalisation of (a, delta)


def act_norm(u):
    return torch.stack([u[..., 0] / ACT_SC[0], u[..., 1] / ACT_SC[1]], -1)


def act_denorm(y):
    return torch.stack([y[..., 0] * ACT_SC[0], y[..., 1] * ACT_SC[1]], -1)


class CondEncoder(nn.Module):
    """camera / radar streams + ego embedding -> three conditioning tokens (shared by both diffusion policies)."""

    def __init__(self, d=128):
        super().__init__()
        self.cam = ObsEncoder(cin=2, z=d)
        self.rad = ObsEncoder(cin=4, z=d)
        self.ego = mlp(NE, d, 128, 1)

    def forward(self, obs, ego):
        return torch.stack([self.cam(obs[:, [0, 1]]), self.rad(obs[:, [2, 3, 4, 5]]), self.ego(ego)], 1)   # B,3,d


def t_embed(t, d):
    half = d // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device).float() / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


def cosine_ab(T, device=None):
    s = 0.008
    x = torch.linspace(0, T, T + 1, device=device)
    ab = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
    return (ab / ab[0])[1:].clamp(1e-4, 0.9999)          # ab[t], t = 0..T-1


class DiffusionDriveNet(nn.Module):
    """DiffusionDrive (Liao et al., CVPR 2025): truncated diffusion policy initialised from K anchor trajectories
    (k-means of demonstrated action chunks); a cascade transformer decoder denoises all anchors jointly while
    attending to the scene tokens and scores them; the top-scored denoised trajectory is executed."""

    def __init__(self, K=20, d=128, T=1000, t_trunc=50):
        super().__init__()
        self.K, self.d, self.T, self.t_trunc = K, d, T, t_trunc
        self.cond = CondEncoder(d)
        self.inp = nn.Linear(CH_H * 2, d)
        self.temb = mlp(d, d, d, 1)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, 4, 256, batch_first=True, norm_first=True), 2)
        self.out = nn.Linear(d, CH_H * 2)
        self.score = nn.Linear(d, 1)
        self.register_buffer('anchors', torch.zeros(K, CH_H, 2))
        betas = torch.linspace(1e-4, 2e-2, T)
        self.register_buffer('ab', torch.cumprod(1 - betas, 0))

    def denoise(self, xt, t, tok):
        B, K = xt.shape[:2]
        q = self.inp(xt.flatten(2)) + self.temb(t_embed(t, self.d))[:, None]
        h = self.dec(q, tok)
        return xt + self.out(h).view(B, K, CH_H, 2), self.score(h)[..., 0]

    def noisy_anchors(self, B, t):
        ab = self.ab[t].view(-1, 1, 1, 1)
        a = self.anchors[None].expand(B, -1, -1, -1)
        return ab.sqrt() * a + (1 - ab).sqrt() * torch.randn_like(a)

    @torch.no_grad()
    def sample(self, obs, ego, steps=2):
        B = obs.shape[0]; tok = self.cond(obs, ego)
        ts = torch.linspace(self.t_trunc, 0, steps + 1).long().tolist()
        x = self.noisy_anchors(B, torch.full((B,), ts[0], device=obs.device, dtype=torch.long))
        for i in range(steps):
            t = torch.full((B,), ts[i], device=obs.device, dtype=torch.long)
            x0, sc = self.denoise(x, t, tok)
            if i < steps - 1:                                   # DDIM step to the next truncated time
                ab, abn = self.ab[ts[i]], self.ab[ts[i + 1]]
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
                x = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
        best = sc.argmax(1)
        return x0[torch.arange(B), best], x0, sc


class DiffusionPlannerNet(nn.Module):
    """Diffusion Planner (Zheng et al., ICLR 2025): DiT-style transformer denoiser over the future action
    sequence conditioned on scene tokens; sampled by a few-step DDIM solver with training-free classifier
    guidance from a differentiable safety/comfort energy."""

    def __init__(self, d=128, T=100):
        super().__init__()
        self.d, self.T = d, T
        self.cond = CondEncoder(d)
        self.inp = nn.Linear(2, d)
        self.pos = nn.Parameter(0.02 * torch.randn(1, CH_H, d))
        self.temb = mlp(d, d, d, 1)
        self.ada = nn.Linear(d, 2 * d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 256, batch_first=True, norm_first=True), 3)
        self.out = nn.Linear(d, 2)
        self.register_buffer('ab', cosine_ab(T))

    def x0(self, xt, t, tok):
        te = self.temb(t_embed(t, self.d))
        sc, sh = self.ada(te).chunk(2, -1)
        h = self.inp(xt) + self.pos
        h = h * (1 + sc[:, None]) + sh[:, None]
        seq = torch.cat([tok + te[:, None], h], 1)
        return self.out(self.enc(seq)[:, tok.shape[1]:])


class BridgeDriveNet(DiffusionDriveNet):
    """BridgeDrive (Liu et al., ICLR 2026): diffusion bridge policy that transports the nearest anchor trajectory
    to the demonstrated trajectory. The forward process is the Brownian bridge
        x_t = (1 - t) y + t a + sig * sqrt(t (1 - t)) * eps,   t in [0, 1],
    which is pinned at the anchor a (t = 1) and at the target y (t = 0), so that the forward and the denoising
    processes are symmetric (no truncated schedule). The denoiser predicts y for all anchors jointly and scores
    them; sampling uses the deterministic (probability-flow) bridge ODE with a few steps."""

    def __init__(self, K=20, d=128, sig=0.5):
        super().__init__(K=K, d=d)
        self.sig = sig

    def denoise(self, xt, t, tok):                     # t in [0,1] (float, shape B)
        return super().denoise(xt, (t * 999).round().long(), tok)

    def bridge(self, y, a, t):
        tt = t.view(-1, *([1] * (y.dim() - 1)))
        return (1 - tt) * y + tt * a + self.sig * (tt * (1 - tt)).sqrt() * torch.randn_like(y)

    @torch.no_grad()
    def sample(self, obs, ego, steps=3, ts=None):
        B = obs.shape[0]; tok = self.cond(obs, ego); ar = torch.arange(B, device=obs.device)
        ts = torch.linspace(1.0, 0.0, steps + 1, device=obs.device) if ts is None else torch.tensor(ts, device=obs.device)
        a = self.anchors[None].expand(B, -1, -1, -1)
        y, sc = self.denoise(a, torch.ones(B, device=obs.device), tok)      # t = 1: classify the anchor
        best = sc.argmax(1)
        yb = y[ar, best][:, None]                                           # current plan estimate
        eps = torch.randn_like(a)
        for i in range(1, len(ts) - 1):
            t, tp = ts[i], ts[i - 1]
            # all anchor tokens share one bridge endpoint, as in training; stochastic first step, then the
            # deterministic bridge ODE keeps the realized noise component
            x = (1 - t) * yb + t * a + self.sig * torch.sqrt(t * (1 - t)) * eps
            y, _ = self.denoise(x, t.expand(B), tok)
            yb = y[ar, best][:, None]
        return yb[:, 0], y, sc


class GuideFlowNet(nn.Module):
    """GuideFlow (Liu et al., CVPR 2026): rectified-flow planner, x_t = (1 - t) x0 + t x1 with x0 ~ N(0, I),
    trained with || v(x_t, t, c) - (x1 - x0) ||^2. The velocity network is conditioned on the scene tokens, a
    plan-anchor token (farthest-point-sampled vocabulary), and a progress (aggressiveness) reward token; the
    anchor and reward conditions are masked with probability 0.2 for classifier-free guidance."""

    def __init__(self, N=16, d=128):
        super().__init__()
        self.N, self.d = N, d
        self.cond = CondEncoder(d)
        self.inp = nn.Linear(2, d)
        self.pos = nn.Parameter(0.02 * torch.randn(1, CH_H, d))
        self.temb = mlp(d, d, d, 1)
        self.anc = nn.Linear(CH_H * 2, d)
        self.rew = mlp(1, d, 64, 1)
        self.null_a = nn.Parameter(torch.zeros(d)); self.null_r = nn.Parameter(torch.zeros(d))
        self.ada = nn.Linear(d, 2 * d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 256, batch_first=True, norm_first=True), 3)
        self.out = nn.Linear(d, 2)
        self.register_buffer('anchors', torch.zeros(N, CH_H, 2))

    def v(self, xt, t, tok, anc=None, rew=None):
        B = xt.shape[0]
        te = self.temb(t_embed(t * 999, self.d))
        ca = self.anc(anc.flatten(1)) if anc is not None else self.null_a.expand(B, -1)
        cr = self.rew(rew[:, None]) if rew is not None else self.null_r.expand(B, -1)
        sc, sh = self.ada(te).chunk(2, -1)
        h = (self.inp(xt) + self.pos) * (1 + sc[:, None]) + sh[:, None]
        seq = torch.cat([tok + te[:, None], ca[:, None], cr[:, None], h], 1)
        return self.out(self.enc(seq)[:, tok.shape[1] + 2:])

