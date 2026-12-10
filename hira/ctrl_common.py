"""Shared control components: risk-field sampling planner, level-set corridor, batched
condensed-QP tracking MPC (FISTA), RLS parameter adaptation, discrete CBF filter,
multimodal object tracker and analytic field rendering from object lists."""
import math
import torch
import torch.nn.functional as F
from .common import *

V = VEH
PH = 12            # planner horizon nodes
PDT = 0.25         # planner node spacing (s)
NM = 30            # tracking MPC horizon (steps of DT)
_cf0 = V['B'] * V['C'] * V['mu0'] * V['m0'] * G * V['lr'] / (V['lf'] + V['lr'])
_cr0 = V['B'] * V['C'] * V['mu0'] * V['m0'] * G * V['lf'] / (V['lf'] + V['lr'])
CF0, CR0 = _cf0, _cr0


def sample_field(Rseq, xq, yq):
    """Rseq [B,H,GX,GY]; xq,yq [B,H,P] (x relative to grid anchor, absolute y) -> [B,H,P]."""
    B, H = Rseq.shape[:2]
    P = xq.shape[-1]
    g = torch.stack([to_norm(yq, Y0, Y1), to_norm(xq, X0, X1)], -1).view(B * H, P, 1, 2)
    out = F.grid_sample(Rseq.reshape(B * H, 1, GX, GY), g, align_corners=False, padding_mode='border')
    return out.view(B, H, P)


def road_field(B):
    yy = YC.to(DEV)
    rr = torch.exp(-(ROAD_HALF - yy.abs()).clamp(min=0) / 0.35)
    rr = torch.where(yy.abs() > ROAD_HALF, torch.ones_like(rr), rr)
    return rr[None, None, :].expand(B, GX, GY)


def combine(Robj, B):
    return 1 - (1 - Robj) * (1 - road_field(B))


# ------------------------------------------------------------------ planner
YF = torch.tensor([-3.6, -2.7, -1.8, -0.9, 0.0, 0.9, 1.8, 2.7, 3.6])
AC = torch.tensor([-7.0, -5.0, -3.0, -1.5, 0.0, 1.0, 2.0])


def candidates(y0, v0, mu_hat, B):
    """returns xs, ys, vs [B,C,PH+1], meta yf [B,C], a [B,C]"""
    yf = torch.cat([YF.to(DEV)[None].expand(B, -1), y0[:, None]], 1)       # B,10
    nY = yf.shape[1]
    ac = AC.to(DEV)[None].expand(B, -1)
    ac = torch.maximum(ac, -0.9 * mu_hat[:, None] * G)
    nA = ac.shape[1]
    t = torch.arange(PH + 1, device=DEV).float() * PDT
    dy = (yf - y0[:, None])
    Ts = []
    for (sp, off, lo_, hi_) in ((1.3, 1.1, 1.0, 3.6), (2.2, 0.8, 1.0, 3.6), (3.0, 0.6, 0.9, 2.0)):
        T = (dy.abs() / sp + off).clamp(lo_, hi_)
        Ts.append(T)
    T = torch.stack(Ts, 1).reshape(B, 3 * nY)                              # B,30
    yfr = yf.repeat(1, 3)
    tau = (t[None, None] / T[..., None]).clamp(0, 1)
    sprof = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ys = y0[:, None, None] + (yfr - y0[:, None])[..., None] * sprof          # B,20,H
    vs = (v0[:, None, None] + ac[..., None] * t[None, None]).clamp(0, 25.0)  # B,7,H
    xs = torch.cumsum(torch.cat([torch.zeros_like(vs[..., :1]), 0.5 * (vs[..., 1:] + vs[..., :-1]) * PDT], -1), -1)
    nL = ys.shape[1]
    Y = ys[:, :, None].expand(B, nL, nA, PH + 1).reshape(B, nL * nA, PH + 1)
    Xs = xs[:, None].expand(B, nL, nA, PH + 1).reshape(B, nL * nA, PH + 1)
    Vs = vs[:, None].expand(B, nL, nA, PH + 1).reshape(B, nL * nA, PH + 1)
    YFm = yfr[:, :, None].expand(B, nL, nA).reshape(B, -1)
    Am = ac[:, None].expand(B, nL, nA).reshape(B, -1)
    return Xs, Y, Vs, YFm, Am


def plan(Rseq, y0, v0, vt, yt, mu_hat, prev_yf=None, w=None, prev_a=None):
    """Sampling-based receding-horizon planner on the (predicted) total risk field.
    Rseq: [B,PH+1,GX,GY] total risk at planner nodes, grid anchored at current ego x."""
    w = w or {}
    B = Rseq.shape[0]
    Xs, Ys, Vs, YFm, Am = candidates(y0, v0, mu_hat, B)
    C = Xs.shape[1]
    vxs = torch.gradient(Xs, dim=-1)[0]; vys = torch.gradient(Ys, dim=-1)[0]
    hd = torch.atan2(vys, vxs.clamp(min=0.05))
    pts = []
    for dl in (-1.9, 0.0, 1.9):
        for dw in (-0.75, 0.0, 0.75):
            pts.append((Xs + dl * torch.cos(hd) - dw * torch.sin(hd), Ys + dl * torch.sin(hd) + dw * torch.cos(hd)))
    xq = torch.stack([p[0] for p in pts], -1)      # B,C,H,9
    yq = torch.stack([p[1] for p in pts], -1)
    xq = xq.permute(0, 2, 1, 3).reshape(B, PH + 1, C * 9)
    yq = yq.permute(0, 2, 1, 3).reshape(B, PH + 1, C * 9)
    r = sample_field(Rseq, xq, yq).view(B, PH + 1, C, 9).amax(-1).permute(0, 2, 1)   # B,C,H
    wh = torch.linspace(1.0, 0.5, PH + 1, device=DEV)
    c_risk = w.get('risk', 25.0) * (r * wh).sum(-1) / wh.sum() * 4.0 + w.get('hard', 200.0) * (r - 0.6).clamp(min=0).amax(-1)
    c_v = w.get('v', 0.6) * ((Vs - vt[:, None, None]) ** 2).mean(-1)
    lane_c = torch.tensor(LANE_C, device=DEV)
    dlane = (YFm[..., None] - lane_c).abs().amin(-1)
    has_y = torch.isfinite(yt)
    c_lane = torch.where(has_y[:, None], w.get('lane', 3.0) * (YFm - torch.nan_to_num(yt)[:, None]) ** 2,
                         w.get('lc', 1.0) * dlane ** 2 + 0.3 * (YFm - y0[:, None]) ** 2)
    c_a = w.get('acc', 0.4) * Am ** 2
    c = c_risk + c_v + c_lane + c_a
    if prev_yf is not None:
        c = c + w.get('hys', 2.0) * ((YFm - prev_yf[:, None]).abs() > 0.5).float()
    if prev_a is not None:
        c = c + w.get('hys_a', 1.5) * ((Am - prev_a[:, None]).abs() > 0.1).float()
    best = c.argmin(1)
    gi = best[:, None, None].expand(B, 1, PH + 1)
    return dict(x=Xs.gather(1, gi)[:, 0], y=Ys.gather(1, gi)[:, 0], v=Vs.gather(1, gi)[:, 0],
                yf=YFm.gather(1, best[:, None])[:, 0], a=Am.gather(1, best[:, None])[:, 0],
                cost=c.gather(1, best[:, None])[:, 0], risk=r.gather(1, gi)[:, 0], allcost=c)


def interp_plan(pl, tq):
    """interpolate plan nodes at times tq [B,N] (seconds since plan) -> x,y,v [B,N]"""
    tn = tq / PDT
    i0 = tn.floor().clamp(0, PH - 1).long(); fr = (tn - i0.float()).clamp(0, 1)
    out = []
    for key in ('x', 'y', 'v'):
        a = pl[key].gather(1, i0); b = pl[key].gather(1, (i0 + 1).clamp(max=PH))
        out.append(a + fr * (b - a))
    return out


def corridor(Rseq, xr, yr, tq, theta):
    """lateral corridor bounds from the risk level set {R < theta} around the reference.
    Rseq [B,PH+1,GX,GY]; xr,yr,tq [B,N] -> lo,hi [B,N]"""
    B, N = xr.shape
    hidx = (tq / PDT).round().clamp(0, PH).long()
    Rn = Rseq.gather(1, hidx[:, :, None, None].expand(B, N, GX, GY))       # B,N,GX,GY
    xc = XC.to(DEV)
    rowm = ((xc[None, None] - xr[..., None]).abs() < 2.3 + 0.5 * DXC).float()   # B,N,GX
    col = (Rn * rowm[..., None]).amax(2)                                   # B,N,GY
    free = col < theta
    c0 = ((yr - Y0) / DYC).floor().clamp(0, GY - 1).long()
    idx = torch.arange(GY, device=DEV)[None, None]
    # contiguous free extent around c0
    lo_i = c0.clone(); hi_i = c0.clone()
    okl = free.gather(2, c0[..., None])[..., 0]
    okh = okl.clone()
    for s in range(1, GY):
        cl = (c0 - s).clamp(min=0); ch = (c0 + s).clamp(max=GY - 1)
        okl = okl & (c0 - s >= 0) & free.gather(2, cl[..., None])[..., 0]
        okh = okh & (c0 + s <= GY - 1) & free.gather(2, ch[..., None])[..., 0]
        lo_i = torch.where(okl, cl, lo_i); hi_i = torch.where(okh, ch, hi_i)
    lo = Y0 + DYC * lo_i.float() + 0.5 * EGO_W + 0.1
    hi = Y0 + DYC * (hi_i.float() + 1) - 0.5 * EGO_W - 0.1
    bad = ~free.gather(2, c0[..., None])[..., 0] | (hi < lo)
    lo = torch.where(bad, yr - 0.4, torch.minimum(lo, yr))
    hi = torch.where(bad, yr + 0.4, torch.maximum(hi, yr))
    return lo, hi


def free_distance(Robj, Vf, xr_path, yr_path, theta, band=1.15):
    """distance ahead along a path (x nodes, y nodes) to the first cell with object risk > theta.
    Returns d [B], v_obj [B]."""
    B = Robj.shape[0]
    xc = XC.to(DEV)[None].expand(B, GX)
    # path lateral position at each row
    yp = torch.empty(B, GX, device=DEV)
    for b in range(1):
        pass
    xp = xr_path; ypn = yr_path
    j = torch.searchsorted(xp.contiguous(), xc.contiguous()).clamp(1, xp.shape[1] - 1)
    x0 = xp.gather(1, j - 1); x1 = xp.gather(1, j); y0 = ypn.gather(1, j - 1); y1 = ypn.gather(1, j)
    fr = ((xc - x0) / (x1 - x0).clamp(min=1e-3)).clamp(0, 1)
    yp = y0 + fr * (y1 - y0)
    yp = torch.where(xc > xp[:, -1:], ypn[:, -1:].expand(B, GX), yp)
    yp = torch.where(xc < xp[:, :1], ypn[:, :1].expand(B, GX), yp)
    m = ((YC.to(DEV)[None, None] - yp[..., None]).abs() < band).float()
    rb = (Robj * m).amax(-1)                                   # B,GX
    vb = (Vf[:, 0] * m * (Robj > theta).float()).sum(-1) / ((m * (Robj > theta).float()).sum(-1) + 1e-6)
    ahead = xc > 2.3
    hit = (rb > theta) & ahead
    first = torch.where(hit, xc, torch.full_like(xc, 1e3)).amin(1)
    rowi = ((first - X0) / DXC).floor().clamp(0, GX - 1).long()
    vo = vb.gather(1, rowi[:, None])[:, 0]
    d = (first - 0.5 * DXC - 2.3).clamp(min=0)
    vo = torch.where(first < 500, vo.clamp(min=0), torch.full_like(vo, 30.0))
    return d, vo


# ------------------------------------------------------------------ QP solver
def fista_box(H, f, lb, ub, u0, Ghinge=None, ghinge=None, rho=0.0, extra_grad=None, iters=60):
    """min 0.5 u'Hu + f'u + rho/2 ||relu(G u + g)||^2 (+ extra smooth term) s.t. lb<=u<=ub.
    H [B,n,n], f [B,n], G [B,m,n], g [B,m]."""
    B, n = f.shape
    v = torch.randn(B, n, 1, device=DEV)
    M = H.clone()
    if Ghinge is not None:
        M = M + rho * Ghinge.transpose(1, 2) @ Ghinge
    for _ in range(12):
        v = M @ v; v = v / (v.norm(dim=1, keepdim=True) + 1e-9)
    Lc = (v.transpose(1, 2) @ M @ v)[:, 0, 0].clamp(min=1e-6) * 1.15 + 1e-3
    u = u0.clamp(lb, ub); y = u.clone(); tk = 1.0
    for _ in range(iters):
        g = (H @ y[..., None])[..., 0] + f
        if Ghinge is not None:
            viol = ((Ghinge @ y[..., None])[..., 0] + ghinge).clamp(min=0)
            g = g + rho * (Ghinge.transpose(1, 2) @ viol[..., None])[..., 0]
        if extra_grad is not None:
            g = g + extra_grad(y)
        un = (y - g / Lc[:, None]).clamp(lb, ub)
        tn = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        y = un + (tk - 1) / tn * (un - u)
        u = un; tk = tn
    return u


def lateral_mpc(xs, yref, psiref, lo, hi, kappa, mu_hat, d_prev, u_warm, w=None, corridor_on=True):
    """xs: measured state [B,8]; yref/psiref/lo/hi [B,NM]. Returns steering sequence [B,NM]."""
    w = w or {}
    B = xs.shape[0]
    vx = xs[:, 3].clamp(min=3.0)
    Cf = CF0 * kappa; Cr = CR0 * kappa
    m, Iz, lf, lr = V['m0'], V['Iz0'], V['lf'], V['lr']
    A = torch.zeros(B, 5, 5, device=DEV)
    A[:, 0, 1] = vx; A[:, 0, 2] = 1.0
    A[:, 1, 3] = 1.0
    A[:, 2, 2] = -(Cf + Cr) / (m * vx); A[:, 2, 3] = -vx - (lf * Cf - lr * Cr) / (m * vx); A[:, 2, 4] = Cf / m
    A[:, 3, 2] = -(lf * Cf - lr * Cr) / (Iz * vx); A[:, 3, 3] = -(lf ** 2 * Cf + lr ** 2 * Cr) / (Iz * vx); A[:, 3, 4] = lf * Cf / Iz
    A[:, 4, 4] = -1.0 / V['tau_d']
    Ad = torch.eye(5, device=DEV)[None] + DT * A
    Bd = torch.zeros(B, 5, 1, device=DEV); Bd[:, 4, 0] = DT / V['tau_d']
    x0 = torch.stack([xs[:, 1], xs[:, 2], xs[:, 4], xs[:, 5], xs[:, 7]], 1)
    Phi = []; Gam = []
    Mx = x0[..., None]; Mu = torch.zeros(B, 5, NM, device=DEV)
    for k in range(NM):
        Mx = Ad @ Mx
        Mu = Ad @ Mu
        Mu[:, :, k:k + 1] = Mu[:, :, k:k + 1] + Bd
        Phi.append(Mx[..., 0]); Gam.append(Mu.clone())
    Phi = torch.stack(Phi, 1)          # B,N,5
    Gam = torch.stack(Gam, 1)          # B,N,5,N
    Gy, Gp, Gr = Gam[:, :, 0], Gam[:, :, 1], Gam[:, :, 3]
    py, pp, pr = Phi[..., 0], Phi[..., 1], Phi[..., 3]
    wy, wp, wr, wu, wdu = w.get('y', 1.0), w.get('psi', 6.0), w.get('r', 1.0), w.get('u', 2.0), w.get('du', 60.0)
    H = wy * Gy.transpose(1, 2) @ Gy + wp * Gp.transpose(1, 2) @ Gp + wr * Gr.transpose(1, 2) @ Gr
    f = wy * (Gy.transpose(1, 2) @ (py - yref)[..., None])[..., 0] + wp * (Gp.transpose(1, 2) @ (pp - psiref)[..., None])[..., 0] \
        + wr * (Gr.transpose(1, 2) @ pr[..., None])[..., 0]
    D = torch.eye(NM, device=DEV) - torch.diag(torch.ones(NM - 1, device=DEV), -1)
    H = H + wu * torch.eye(NM, device=DEV)[None] + wdu * (D.T @ D)[None]
    e0 = torch.zeros(B, NM, device=DEV); e0[:, 0] = d_prev
    f = f - wdu * (D.T @ e0[..., None])[..., 0]
    alim = 0.85 * mu_hat * G
    Gs = [vx[:, None, None] * Gr, -vx[:, None, None] * Gr]
    gs = [vx[:, None] * pr - alim[:, None], -vx[:, None] * pr - alim[:, None]]
    if corridor_on:
        Gs += [-Gy, Gy]; gs += [lo - py, py - hi]
    Gh = torch.cat(Gs, 1); gh = torch.cat(gs, 1)
    u = fista_box(H, f, -V['dmax'], V['dmax'], u_warm, Gh, gh, rho=w.get('rho', 60.0), iters=50)
    return u


class ARX:
    """Longitudinal vehicle-acceleration ARX model identified online by RLS with forgetting
    and projection: a_{k+1} = th . [a_k, u_k, u_{k-1}, u_{k-2}, u_{k-3}, v_k^2/100, 1]."""

    def __init__(self, B, lam=0.995, p0=0.02, theta=None):
        al = DT / 0.25
        th = torch.tensor([1 - al, 0.0, al, 0.0, 0.0, -al * V['cd'] * 100 / V['m0'], -al * V['crr'] * G], device=DEV)
        self.th = th[None].repeat(B, 1) if theta is None else theta.clone()
        self.th0 = self.th.clone()
        self.P = p0 * torch.eye(7, device=DEV)[None].repeat(B, 1, 1)
        self.lam = lam; self.ub = torch.zeros(B, 4, device=DEV)
        self.a_prev = torch.zeros(B, device=DEV); self.phi_prev = None
        self.err = torch.zeros(B, device=DEV)

    def regress(self, a, v):
        return torch.cat([a[:, None], self.ub, (v ** 2 / 100.0)[:, None], torch.ones_like(a)[:, None]], 1)

    def update(self, a_meas, v, ok, enable=True):
        if self.phi_prev is not None:
            pred = (self.phi_prev * self.th).sum(1)
            self.err = a_meas - pred
            if enable:
                phi = self.phi_prev[..., None]
                Pphi = self.P @ phi
                den = self.lam + (phi.transpose(1, 2) @ Pphi)[:, 0, 0]
                K = Pphi[..., 0] / den[:, None]
                okf = ok.float()[:, None]
                self.th = self.th + okf * K * self.err[:, None]
                Pn = (self.P - K[..., None] @ Pphi.transpose(1, 2)) / self.lam
                Pn = 0.5 * (Pn + Pn.transpose(1, 2))
                tr = torch.diagonal(Pn, dim1=1, dim2=2).sum(1)
                Pn = torch.where((tr > 5.0)[:, None, None], self.P, Pn)
                self.P = torch.where(ok[:, None, None], Pn, self.P)
                self.th[:, 0] = self.th[:, 0].clamp(0.4, 0.98)
                self.th[:, 1:5] = self.th[:, 1:5].clamp(-0.05, 0.6)
        self.a_prev = a_meas

    def push(self, u, a_meas, v):
        self.ub = torch.roll(self.ub, 1, 1); self.ub[:, 0] = u
        self.phi_prev = self.regress(a_meas, v)

    def dc_gain(self):
        return (self.th[:, 1:5].sum(1) / (1 - self.th[:, 0]).clamp(min=0.02)).clamp(0.3, 1.5)

    def tau(self):
        return DT / (1 - self.th[:, 0]).clamp(min=0.02)

    def predict_matrix(self, a0, vref):
        """a_k (k=1..NM) = c + Ga u  given current a0 and future inputs u_0..u_{NM-1}."""
        B = a0.shape[0]
        th = self.th
        c = torch.zeros(B, NM, device=DEV); Ga = torch.zeros(B, NM, NM, device=DEV)
        a_c = a0.clone(); a_g = torch.zeros(B, NM, device=DEV)
        past = self.ub.clone()   # u_{-1}, u_{-2}, u_{-3}, u_{-4}
        for k in range(NM):
            # regressor uses u_k, u_{k-1}, u_{k-2}, u_{k-3}
            cc = th[:, 0] * a_c + th[:, 5] * vref[:, k] ** 2 / 100.0 + th[:, 6]
            gg = th[:, 0:1] * a_g
            for j in range(4):
                idx = k - j
                if idx >= 0:
                    gg[:, idx] = gg[:, idx] + th[:, 1 + j]
                else:
                    cc = cc + th[:, 1 + j] * past[:, -idx - 1]
            c[:, k] = cc; Ga[:, k] = gg
            a_c = cc; a_g = gg
        return c, Ga


def long_mpc(arx, a0, v0, sref, vref, vmax, mu_hat, u_warm, w=None):
    """condensed longitudinal MPC with ARX prediction, energy term and soft speed/traction bounds."""
    w = w or {}
    B = a0.shape[0]
    c, Ga = arx.predict_matrix(a0, vref)
    Lt = torch.tril(torch.ones(NM, NM, device=DEV)) * DT
    cv = v0[:, None] + (Lt @ c[..., None])[..., 0]; Gv = Lt @ Ga
    cs = (Lt @ cv[..., None])[..., 0]; Gs = Lt @ Gv
    ws, wv, wa, wdu, wu = w.get('s', 0.03), w.get('v', 1.0), w.get('a', 0.15), w.get('du', 2.5), w.get('u', 0.02)
    H = ws * Gs.transpose(1, 2) @ Gs + wv * Gv.transpose(1, 2) @ Gv + wa * Ga.transpose(1, 2) @ Ga + wu * torch.eye(NM, device=DEV)
    f = ws * (Gs.transpose(1, 2) @ (cs - sref)[..., None])[..., 0] + wv * (Gv.transpose(1, 2) @ (cv - vref)[..., None])[..., 0] \
        + wa * (Ga.transpose(1, 2) @ c[..., None])[..., 0]
    D = torch.eye(NM, device=DEV) - torch.diag(torch.ones(NM - 1, device=DEV), -1)
    H = H + wdu * (D.T @ D)[None]
    e0 = torch.zeros(B, NM, device=DEV); e0[:, 0] = arx.ub[:, 0]
    f = f - wdu * (D.T @ e0[..., None])[..., 0]
    alim = 0.92 * mu_hat * G
    Gh = torch.cat([Gv, -Ga, Ga], 1)
    gh = torch.cat([cv - vmax, -c - alim[:, None], c - alim[:, None]], 1)
    wE = w.get('E', 0.004)

    def eg(u):
        a = c + (Ga @ u[..., None])[..., 0]
        return wE * (Ga.transpose(1, 2) @ (torch.sigmoid(4 * a) * vref)[..., None])[..., 0]

    u = fista_box(H, f, V['amin'], V['amax'], u_warm, Gh, gh, rho=w.get('rho', 8.0), extra_grad=eg, iters=60)
    return u


class LatAdapt:
    """RLS estimate of the cornering-stiffness scale kappa (=> friction estimate) and a
    traction-saturation friction observer."""

    def __init__(self, B, lam=0.99, enable=True, p0=0.01, pmax=0.2, exc=0.006, amax=1e3, axmax=1e3):
        self.k = torch.ones(B, device=DEV); self.P = torch.full((B,), p0, device=DEV)
        self.lam = lam; self.enable = enable; self.pmax = pmax; self.exc = exc; self.amax = amax; self.axmax = axmax
        self.mu_tr = torch.ones(B, device=DEV)
        self.err = torch.zeros(B, device=DEV)

    def update(self, xs, imu, gdc, arx_pred_a, ok):
        """kappa = C/C0 (stiffness scale ~ mu/mu0); the mass/inertia are taken from the ARX gain estimate."""
        lf, lr = V['lf'], V['lr']
        mr = 1.0 / (gdc if gdc is not None else torch.ones_like(xs[:, 0])).clamp(0.5, 1.5)
        vx = xs[:, 3].clamp(min=3.0); vy = xs[:, 4]; r = xs[:, 5]; d = xs[:, 7]
        af = d - (vy + lf * r) / vx; ar = -(vy - lr * r) / vx
        y1 = mr * V['m0'] * (imu[:, 1] + vx * r) / 1e4; y2 = mr * V['Iz0'] * imu[:, 2] / 1e4
        p1 = (CF0 * af + CR0 * ar) / 1e4; p2 = (lf * CF0 * af - lr * CR0 * ar) / 1e4
        pred1 = self.k * p1; pred2 = self.k * p2
        self.err = (y1 - pred1).abs() + (y2 - pred2).abs()
        if self.enable:
            exc = (af.abs() + ar.abs() > self.exc) & (af.abs() < self.amax) & (ar.abs() < self.amax) & (imu[:, 0].abs() < self.axmax) & ok
            num = p1 * (y1 - pred1) + p2 * (y2 - pred2)
            den = self.lam + self.P * (p1 ** 2 + p2 ** 2)
            kn = self.k + self.P * num / den
            Pn = (self.P - self.P ** 2 * (p1 ** 2 + p2 ** 2) / den) / self.lam
            self.k = torch.where(exc, kn.clamp(0.25, 1.25), self.k)
            self.P = torch.where(exc, Pn.clamp(1e-4, self.pmax), self.P)
            # traction observer: commanded deceleration not realised -> friction-limited
            a_tot = torch.sqrt(imu[:, 0] ** 2 + (imu[:, 1] + vx * r) ** 2)
            sat = (arx_pred_a < -2.0) & (imu[:, 0] > 0.75 * arx_pred_a) & ok
            self.mu_tr = torch.where(sat, torch.minimum(self.mu_tr, a_tot / G + 0.04), (self.mu_tr + 0.02 * DT).clamp(max=1.0))

    def mu_lcb(self, gdc=None, beta=2.0):
        """lower confidence bound of the friction estimate used by the safety-critical layers."""
        k_l = (self.k - beta * torch.sqrt(self.P)).clamp(min=0.25)
        mu_lat = (V['mu0'] * k_l).clamp(0.2, 1.0)
        return torch.minimum(mu_lat, self.mu_tr).clamp(0.2, 1.0)

    def mu(self, gdc=None):
        mu_lat = (V['mu0'] * self.k).clamp(0.2, 1.0)
        return torch.minimum(mu_lat, self.mu_tr).clamp(0.2, 1.0)


def cbf_filter(a_des, xs, Robj, Vf, mu_hat, gdc, tau, theta=0.5, gamma=0.25, d0=2.0):
    """discrete CBF on longitudinal clearance along the current heading line + lateral side guard.
    returns limited acceleration (physical) and steering clamps (lo, hi)."""
    B = xs.shape[0]
    v = xs[:, 3]; y = xs[:, 1]; psi = xs[:, 2]
    xc = XC.to(DEV)
    xp = torch.stack([xc[0] + 0 * v, xc[-1] + 0 * v], 1)
    yp = torch.stack([y + xc[0] * torch.tan(psi), y + xc[-1] * torch.tan(psi)], 1)
    d, vo = free_distance(Robj, Vf, xp, yp, theta, band=1.2)
    bmax = torch.minimum(0.85 * mu_hat * G, 7.5 * gdc)
    dd = d0 + v * tau
    h = d - dd - (v ** 2 - vo ** 2).clamp(min=0) / (2 * bmax)
    W = vo ** 2 + 2 * bmax * (d - (v - vo) * DT - dd - (1 - gamma) * h)
    amax = torch.where(W > 0, (torch.sqrt(W.clamp(min=0)) - v) / DT, -bmax)
    # h uses the pessimistic braking capacity; the command itself may use the full braking authority
    a = torch.minimum(a_des, torch.maximum(amax, V['amin'] * gdc))
    # lateral guard
    rows = (xc.abs() < 2.4)
    ycm = YC.to(DEV)
    lm = ((ycm > 0.0)[None] & ((ycm[None] - y[:, None]) > 0.95) & ((ycm[None] - y[:, None]) < 1.5)).float()
    rm = (((ycm[None] - y[:, None]) < -0.95) & ((ycm[None] - y[:, None]) > -1.5)).float()
    lm = (((ycm[None] - y[:, None]) > 0.95) & ((ycm[None] - y[:, None]) < 1.5)).float()
    Rr = Robj[:, rows].amax(1)
    vlat = v * torch.sin(psi) + xs[:, 4]
    left = ((Rr * lm).amax(1) > theta + 0.1) & (vlat > 0.25)
    right = ((Rr * rm).amax(1) > theta + 0.1) & (vlat < -0.25)
    dlo = torch.where(right, torch.zeros_like(v), torch.full_like(v, -V['dmax']))
    dhi = torch.where(left, torch.zeros_like(v), torch.full_like(v, V['dmax']))
    return a, dlo, dhi, h


# ------------------------------------------------------------------ object list utilities
def camera_detections(cam, thr=0.55, K=8):
    """BEV camera peak detection (NMS by max-pooling) -> [B,K,3] (x_rel, y, valid)."""
    B = cam.shape[0]
    mp = F.max_pool2d(cam[:, None], (5, 5), 1, (2, 2))[:, 0]
    pk = (cam >= mp) & (cam > thr)
    sc = torch.where(pk, cam, torch.zeros_like(cam)).view(B, -1)
    val, idx = sc.topk(K, 1)
    xi = idx // GY; yi = idx % GY
    return torch.stack([XC.to(DEV)[xi], YC.to(DEV)[yi], (val > 0).float()], -1)


class Tracker:
    """constant-velocity multi-object tracker fusing radar (pos+vel) and camera (pos) detections."""

    def __init__(self, B, M=10):
        self.T = torch.zeros(B, M, 6, device=DEV)   # x_abs, y, vx, vy, age, valid
        self.B = B; self.M = M

    def step(self, ego_x, rlist, camdet=None):
        T = self.T
        T[:, :, 0] += T[:, :, 2] * DT; T[:, :, 1] += T[:, :, 3] * DT; T[:, :, 4] += DT
        dets = []
        for k in range(rlist.shape[1]):
            dets.append((rlist[:, k, 0] + ego_x, rlist[:, k, 1], rlist[:, k, 2], rlist[:, k, 3], rlist[:, k, 4] > 0.5, True))
        if camdet is not None:
            for k in range(camdet.shape[1]):
                dets.append((camdet[:, k, 0] + ego_x, camdet[:, k, 1], None, None, camdet[:, k, 2] > 0.5, False))
        ar = torch.arange(self.B, device=DEV)
        for (dx, dy, dvx, dvy, valid, isr) in dets:
            dist = torch.sqrt((T[:, :, 0] - dx[:, None]) ** 2 + (2 * (T[:, :, 1] - dy[:, None])) ** 2)
            dist = torch.where(T[:, :, 5] > 0.5, dist, torch.full_like(dist, 1e3))
            dm, j = dist.min(1)
            assoc = valid & (dm < 3.0)
            # update associated
            tj = T[ar, j]
            nx = 0.4 * tj[:, 0] + 0.6 * dx; ny = 0.4 * tj[:, 1] + 0.6 * dy
            if isr:
                nvx = 0.5 * tj[:, 2] + 0.5 * dvx; nvy = 0.5 * tj[:, 3] + 0.5 * dvy
            else:
                nvx = tj[:, 2] + 0.15 * (dx - tj[:, 0]) / DT * DT * 4; nvy = tj[:, 3] + 0.1 * (dy - tj[:, 1])
            upd = torch.stack([nx, ny, nvx, nvy, torch.zeros_like(nx), torch.ones_like(nx)], 1)
            T[ar, j] = torch.where(assoc[:, None], upd, tj)
            # spawn
            free = T[:, :, 5] < 0.5
            has = free.any(1)
            fj = free.float().argmax(1)
            sp = valid & ~assoc & has
            init = torch.stack([dx, dy, dvx if isr else torch.zeros_like(dx), dvy if isr else torch.zeros_like(dx),
                                torch.zeros_like(dx), torch.ones_like(dx)], 1)
            T[ar, fj] = torch.where(sp[:, None], init, T[ar, fj])
        T[:, :, 5] = torch.where(T[:, :, 4] > 0.6, torch.zeros_like(T[:, :, 5]), T[:, :, 5])
        self.T = T
        return T


def field_from_tracks(T, ego_x, size=(4.6, 1.9), t_ahead=0.0):
    """analytic risk field from tracked objects (relative grid at ego_x), optional CV extrapolation."""
    B, M = T.shape[:2]
    gx = ego_x[:, None] + XC.to(DEV)[None]; gy = YC.to(DEV)[None].expand(B, GY)
    ox = T[:, :, 0] + T[:, :, 2] * t_ahead; oy = T[:, :, 1] + T[:, :, 3] * t_ahead
    dx = gx[:, None, :, None] - ox[:, :, None, None]
    dy = gy[:, None, None, :] - oy[:, :, None, None]
    ex = (dx.abs() - 0.5 * size[0]).clamp(min=0); ey = (dy.abs() - 0.5 * size[1]).clamp(min=0)
    r = torch.exp(-0.5 * (ex / 1.6) ** 2 - 0.5 * (ey / 0.55) ** 2) * T[:, :, 5, None, None]
    R = 1 - torch.prod(1 - r, 1)
    wgt = r / (r.sum(1, keepdim=True) + 1e-6)
    vx = (wgt * T[:, :, 2, None, None]).sum(1); vy = (wgt * T[:, :, 3, None, None]).sum(1)
    msk = (R > 0.05).float()
    return R, torch.stack([vx * msk, vy * msk], 1)
