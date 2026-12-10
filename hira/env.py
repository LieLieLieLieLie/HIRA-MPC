"""Batched GPU driving simulator: dynamic bicycle with Pacejka tyres, actuator lag/delay,
IDM traffic with cut-ins and braking events, sudden obstacles, multimodal sensors
(BEV camera raster + radar object list) and the analytical (ground-truth) risk field."""
import math
import torch
import torch.nn.functional as F
from .common import *

V = VEH


class Scen:
    """Per-episode scenario parameters (all tensors of shape [B])."""
    pass


def _u(gen, B, lo, hi):
    return lo + (hi - lo) * torch.rand(B, generator=gen, device=DEV)


def make_scenarios(family, B, seed, train=False):
    gen = torch.Generator(device=DEV); gen.manual_seed(int(seed))
    s = Scen(); s.family = family; s.B = B
    one = torch.ones(B, device=DEV)
    s.mu = _u(gen, B, 0.85, 0.95)
    s.mass = _u(gen, B, 1.0, 1.1)
    s.tau_a = 0.25 * one
    s.delay = torch.ones(B, dtype=torch.long, device=DEV)
    s.cam_sig = 0.05 * one
    s.fog = 1e4 * one
    s.speckle = 0.0 * one
    s.radar_drop = 0.05 * one
    s.radar_pos = 0.25 * one
    s.static_pd = 0.25 * one
    s.v_target0 = _u(gen, B, 16.5, 17.5)
    s.v_target1 = s.v_target0.clone()
    s.lane_target0 = torch.full((B,), float('nan'), device=DEV)
    s.lane_target1 = s.lane_target0.clone()
    s.t_switch = 1e3 * one
    s.t_brake = 1e3 * one
    s.brake_dec = 4.5 * one
    s.t_cut = 1e3 * one
    s.t_pop = 1e3 * one
    s.ped = torch.zeros(B, dtype=torch.bool, device=DEV)
    s.pop_dx = _u(gen, B, 25.0, 31.0)
    s.lead_x = _u(gen, B, 30.0, 40.0)
    s.lead_v = _u(gen, B, 12.5, 14.5)
    s.cut_on = torch.zeros(B, dtype=torch.bool, device=DEV)
    s.fault = torch.zeros(B, dtype=torch.long, device=DEV)   # 0 none, 1 camera, 2 prediction, 3 actuator
    s.t_fault = 1e3 * one
    if family in ('nominal', 'lowmu'):
        s.t_brake = _u(gen, B, 2.5, 5.0)
        s.brake_dec = _u(gen, B, 4.0, 6.0)
    if family == 'lowmu':
        s.mu = _u(gen, B, 0.35, 0.50)
    if family == 'payload':
        s.mass = _u(gen, B, 1.5, 1.8)
        s.tau_a = _u(gen, B, 0.45, 0.60)
        s.delay = 3 * torch.ones(B, dtype=torch.long, device=DEV)
        s.cut_on[:] = True
        s.t_cut = _u(gen, B, 3.0, 4.5)
        s.t_brake = _u(gen, B, 5.5, 7.0)
    if family == 'sensor':
        s.cam_sig = _u(gen, B, 0.15, 0.22)
        s.fog = _u(gen, B, 25.0, 40.0)
        s.speckle = 0.012 * one
        s.radar_drop = _u(gen, B, 0.30, 0.40)
        s.radar_pos = 0.5 * one
        s.cut_on[:] = True
        s.t_cut = _u(gen, B, 3.0, 4.5)
    if family == 'popout':
        s.mu = _u(gen, B, 0.6, 0.9) if not train else s.mu
        s.t_pop = _u(gen, B, 3.0, 5.0)
        s.ped = torch.rand(B, generator=gen, device=DEV) < 0.5
        s.lead_x = _u(gen, B, 70.0, 85.0)
        s.lead_v = _u(gen, B, 15.0, 16.0)
    if family == 'compound':   # simultaneous physical, sensing and environmental shift
        s.mu = _u(gen, B, 0.55, 0.70)
        s.mass = _u(gen, B, 1.25, 1.45)
        s.tau_a = _u(gen, B, 0.33, 0.43)
        s.delay = 2 * torch.ones(B, dtype=torch.long, device=DEV)
        s.cam_sig = _u(gen, B, 0.08, 0.13)
        s.fog = _u(gen, B, 45.0, 70.0)
        s.speckle = 0.006 * one
        s.radar_drop = _u(gen, B, 0.15, 0.25)
        s.radar_pos = 0.35 * one
        s.t_pop = _u(gen, B, 3.0, 5.0)
        s.ped = torch.rand(B, generator=gen, device=DEV) < 0.5
        s.lead_x = _u(gen, B, 70.0, 85.0)
        s.lead_v = _u(gen, B, 15.0, 16.0)
    if family == 'task':
        s.t_switch = _u(gen, B, 4.0, 6.0)
        s.v_target1 = _u(gen, B, 10.0, 12.0)
        s.lane_target1 = torch.full((B,), -3.6, device=DEV)
    if train:   # nominal sensing / dynamics only for offline training data
        s.cam_sig = 0.05 * one; s.fog = 1e4 * one; s.speckle = 0 * one
        s.radar_drop = 0.05 * one; s.radar_pos = 0.25 * one
        s.mu = _u(gen, B, 0.85, 0.95); s.mass = _u(gen, B, 1.0, 1.1)
        s.tau_a = 0.25 * one; s.delay[:] = 1
        s.v_target1 = s.v_target0.clone(); s.lane_target1[:] = float('nan')
        s.t_switch[:] = 1e3
    s.gen = gen
    return s


class DrivingEnv:
    def __init__(self, scen, record=False):
        self.s = scen; B = scen.B; self.B = B
        self.t = 0.0; self.k = 0
        # ego state: x y psi vx vy r a_act delta
        self.x = torch.zeros(B, 8, device=DEV)
        self.x[:, 3] = 15.0
        self.ubuf = torch.zeros(B, 4, device=DEV)      # delayed accel command buffer
        self.u_prev = torch.zeros(B, 2, device=DEV)
        # objects: x y vx vy L W active type(0 veh,1 debris,2 ped) vdes
        o = torch.zeros(B, K_OBJ, 9, device=DEV)
        gen = scen.gen
        o[:, 0] = torch.stack([scen.lead_x, 0 * scen.lead_x, scen.lead_v, 0 * scen.lead_v,
                               4.6 + 0 * scen.lead_v, 1.9 + 0 * scen.lead_v, 1 + 0 * scen.lead_v,
                               0 * scen.lead_v, scen.lead_v], 1)
        x1 = _u(gen, B, -12.0, 18.0); v1 = _u(gen, B, 15.0, 17.5)
        o[:, 1] = torch.stack([x1, 3.6 + 0 * x1, v1, 0 * x1, 4.8 + 0 * x1, 1.95 + 0 * x1, 1 + 0 * x1, 0 * x1, v1], 1)
        x2 = _u(gen, B, 40.0, 60.0); v2 = _u(gen, B, 12.0, 14.0)
        o[:, 2] = torch.stack([x2, -3.6 + 0 * x2, v2, 0 * x2, 4.6 + 0 * x2, 1.9 + 0 * x2, 1 + 0 * x2, 0 * x2, v2], 1)
        x3 = torch.where(scen.cut_on, _u(gen, B, 13.0, 18.0), _u(gen, B, -45.0, -35.0))
        v3 = torch.where(scen.cut_on, _u(gen, B, 13.0, 14.0), _u(gen, B, 14.0, 15.0))
        y3 = torch.where(scen.cut_on, 3.6 + 0 * x3, -3.6 + 0 * x3)
        o[:, 3] = torch.stack([x3, y3, v3, 0 * x3, 4.6 + 0 * x3, 1.9 + 0 * x3, 1 + 0 * x3, 0 * x3, v3], 1)
        o[:, 4, 4] = 1.6; o[:, 4, 5] = 1.4; o[:, 4, 7] = 1     # debris (inactive until pop)
        o[:, 5, 4] = 0.6; o[:, 5, 5] = 0.6; o[:, 5, 7] = 2     # pedestrian
        self.o = o
        self.done = torch.zeros(B, dtype=torch.bool, device=DEV)
        self.collided = torch.zeros(B, dtype=torch.bool, device=DEV)
        self.offroad = torch.zeros(B, dtype=torch.bool, device=DEV)
        self.braking = torch.zeros(B, device=DEV)
        self.energy = torch.zeros(B, device=DEV)
        self.record = record
        self.log = {k: [] for k in ('ego', 'obj', 'u', 'risk', 'clear', 'ttc', 'vtar', 'ytar')}
        self.cam_stuck = None
        self._pop_y = torch.zeros(B, device=DEV)

    # ---------------- task ----------------
    def targets(self):
        s = self.s
        sw = self.t >= s.t_switch
        vt = torch.where(sw, s.v_target1, s.v_target0)
        yt = torch.where(sw, s.lane_target1, s.lane_target0)
        return vt, yt

    # ---------------- traffic ----------------
    def _traffic_step(self):
        s = self.s; o = self.o; dt = DT; t = self.t
        ex = self.x
        # pop-out activation
        pop = (t >= s.t_pop) & (o[:, 4, 6] < 0.5)
        if pop.any():
            lane_y = torch.tensor(LANE_C, device=DEV)
            ey = ex[:, 1]
            ly = lane_y[torch.argmin((ey[:, None] - lane_y[None]).abs(), 1)]
            o[pop, 4, 0] = ex[pop, 0] + s.pop_dx[pop]
            o[pop, 4, 1] = ly[pop]
            o[pop, 4, 6] = 1.0
            self._pop_y[pop] = ly[pop]
            pm = pop & s.ped
            o[pm, 5, 0] = ex[pm, 0] + s.pop_dx[pm] + 12.0
            o[pm, 5, 1] = -6.3
            o[pm, 5, 3] = 1.4
            o[pm, 5, 6] = 1.0
        # pedestrian motion (stops at far edge)
        o[:, 5, 1] = torch.clamp(o[:, 5, 1] + o[:, 5, 3] * dt * o[:, 5, 6], max=6.5)
        # IDM for vehicle slots 0..3 ; leaders include all active objects and ego
        xs = torch.cat([o[:, :, 0], ex[:, 0:1]], 1)
        ys = torch.cat([o[:, :, 1], ex[:, 1:2]], 1)
        vs = torch.cat([o[:, :, 2], ex[:, 3:4]], 1)
        Ls = torch.cat([o[:, :, 4], torch.full_like(ex[:, :1], EGO_L)], 1)
        act = torch.cat([o[:, :, 6], torch.ones_like(ex[:, :1])], 1)
        for k in range(4):
            same = ((ys - o[:, k:k + 1, 1]).abs() < 1.9) & (act > 0.5)
            same[:, k] = False
            ahead = xs > o[:, k:k + 1, 0]
            gap = xs - o[:, k:k + 1, 0] - 0.5 * (Ls + o[:, k:k + 1, 4])
            gap = torch.where(same & ahead, gap, torch.full_like(gap, 1e3))
            gmin, idx = gap.min(1)
            vl = vs.gather(1, idx[:, None])[:, 0]
            v = o[:, k, 2]; v0 = o[:, k, 8]
            sstar = 2.0 + v * 1.2 + v * (v - vl) / (2 * math.sqrt(1.5 * 2.0))
            acc = 1.5 * (1 - (v / v0.clamp(min=1)) ** 4 - (sstar.clamp(min=0) / gmin.clamp(min=0.5)) ** 2)
            acc = acc.clamp(-7.0, 1.5)
            if k == 0:
                br = (t >= s.t_brake) & (t < s.t_brake + 2.0)
                acc = torch.where(br, torch.minimum(-s.brake_dec, acc), acc)
                rec = (t >= s.t_brake + 2.0) & (t < s.t_brake + 8.0)
                acc = torch.where(rec, torch.minimum(acc, 0.0 * acc + 0.8), acc)
            acc = torch.maximum(acc, -s.mu * G)
            o[:, k, 2] = (v + acc * dt).clamp(min=0.0)
            o[:, k, 0] = o[:, k, 0] + o[:, k, 2] * dt
        # cut-in lateral motion
        cut = s.cut_on & (t >= s.t_cut) & (o[:, 3, 1] > 0.0)
        o[:, 3, 3] = torch.where(cut, -1.3 * torch.ones_like(o[:, 3, 3]), torch.zeros_like(o[:, 3, 3]))
        o[:, 3, 1] = torch.clamp(o[:, 3, 1] + o[:, 3, 3] * dt, min=0.0)

    # ---------------- ego dynamics ----------------
    def ego_derivs(self, x, a_cmd_eff, d_cmd, mu, mass, tau_a):
        m = V['m0'] * mass; Iz = V['Iz0'] * mass
        lf, lr = V['lf'], V['lr']; L = lf + lr
        vx = x[:, 3].clamp(min=1.0); vy = x[:, 4]; r = x[:, 5]; a = x[:, 6]; d = x[:, 7]
        af = d - torch.atan((vy + lf * r) / vx)
        ar = -torch.atan((vy - lr * r) / vx)
        Fzf = m * G * lr / L; Fzr = m * G * lf / L
        Fyf = mu * Fzf * torch.sin(V['C'] * torch.atan(V['B'] * af))
        Fyr = mu * Fzr * torch.sin(V['C'] * torch.atan(V['B'] * ar))
        # traction force from (nominal-mass normalised) command; friction circle
        Fx = V['m0'] * a
        Fmax = torch.sqrt(((mu * m * G) ** 2 - (Fyf + Fyr) ** 2).clamp(min=(0.15 * mu * m * G) ** 2))
        Fx = torch.maximum(torch.minimum(Fx, Fmax), -Fmax)
        drag = V['cd'] * vx ** 2 + V['crr'] * m * G * (vx > 0.3).float()
        dvx = (Fx - drag) / m + vy * r
        dvy = (Fyf * torch.cos(d) + Fyr) / m - vx * r
        dr = (lf * Fyf * torch.cos(d) - lr * Fyr) / Iz
        psi = x[:, 2]
        dX = vx * torch.cos(psi) - vy * torch.sin(psi)
        dY = vx * torch.sin(psi) + vy * torch.cos(psi)
        da = (a_cmd_eff - a) / tau_a
        dd = ((d_cmd - d) / V['tau_d']).clamp(-V['drate'], V['drate'])
        return torch.stack([dX, dY, r, dvx, dvy, dr, da, dd], 1), Fx

    def step(self, u):
        """u: [B,2] = (accel command m/s^2 normalised to nominal mass, steering command rad)."""
        s = self.s; B = self.B
        u = u.clone()
        u[:, 0] = u[:, 0].clamp(V['amin'], V['amax']); u[:, 1] = u[:, 1].clamp(-V['dmax'], V['dmax'])
        # actuator fault (injected): steering bias + brake gain loss
        if (s.fault == 3).any():
            fa = (s.fault == 3) & (self.t >= s.t_fault)
            u[fa, 1] = u[fa, 1] + 0.03
            u[fa, 0] = torch.where(u[fa, 0] < 0, 0.6 * u[fa, 0], u[fa, 0])
        self.ubuf = torch.roll(self.ubuf, 1, 1); self.ubuf[:, 0] = u[:, 0]
        a_eff = self.ubuf.gather(1, s.delay.clamp(0, 3)[:, None])[:, 0]
        act = (~self.done).float()[:, None]
        x0 = self.x.clone()
        h = DT / 2
        Pt = torch.zeros(B, device=DEV)
        for _ in range(2):
            dx, Fx = self.ego_derivs(self.x, a_eff, u[:, 1], s.mu, s.mass, s.tau_a)
            self.x = self.x + h * dx * act
            self.x[:, 3] = self.x[:, 3].clamp(min=0.0)
            Pt = Pt + 0.5 * Fx * self.x[:, 3]
        # energy (electric drive, regen 60 %), kWh
        Pel = torch.where(Pt > 0, Pt / 0.90, 0.6 * Pt) + 500.0
        self.energy = self.energy + Pel * DT / 3.6e6 * (~self.done).float()
        self.u_prev = u
        self.acc = (self.x[:, 3:6] - x0[:, 3:6]) / DT
        self._traffic_step()
        self.t += DT; self.k += 1
        self._check()
        if self.record:
            self._rec(u)
        return self.x

    # ---------------- geometry / metrics ----------------
    def circles(self):
        """ego footprint circles (3) and object circles (3 per vehicle, 1 debris/ped)."""
        ex = self.x
        offs = torch.tensor([-1.5, 0.0, 1.5], device=DEV)
        ec = torch.stack([ex[:, 0:1] + offs * torch.cos(ex[:, 2:3]), ex[:, 1:2] + offs * torch.sin(ex[:, 2:3])], -1)
        o = self.o
        oc = torch.stack([o[:, :, 0:1] + offs * (o[:, :, 7:8] == 0).float(), o[:, :, 1:2] + 0 * offs], -1)  # B,K,3,2
        orad = torch.where(o[:, :, 7] == 0, 1.0, torch.where(o[:, :, 7] == 1, 0.85, 0.45))
        return ec, 0.98, oc, orad

    def clearance(self):
        ec, er, oc, orad = self.circles()
        d = (ec[:, None, :, None, :] - oc[:, :, None, :, :]).norm(dim=-1)  # B,K,3,3
        d = d - er - orad[:, :, None, None]
        d = d.amin((2, 3))
        d = torch.where(self.o[:, :, 6] > 0.5, d, torch.full_like(d, 50.0))
        return d.amin(1)

    def ttc(self):
        ex = self.x; o = self.o
        lat = (o[:, :, 1] - ex[:, 1:2]).abs() < 0.5 * (o[:, :, 5] + EGO_W) + 0.3
        gap = o[:, :, 0] - ex[:, 0:1] - 0.5 * (o[:, :, 4] + EGO_L)
        cl = ex[:, 3:4] - o[:, :, 2]
        ttc = torch.where(lat & (gap > -0.5) & (cl > 0.05) & (o[:, :, 6] > 0.5), gap.clamp(min=0) / cl, torch.full_like(gap, 20.0))
        return ttc.amin(1).clamp(max=20.0)

    def _check(self):
        cl = self.clearance()
        hit = cl < 0.0
        off = (self.x[:, 1].abs() + 0.5 * EGO_W) > ROAD_HALF + 0.3
        newd = (hit | off) & ~self.done
        self.collided |= hit & ~self.done
        self.offroad |= off & ~self.done
        self.done |= newd

    def _rec(self, u):
        self.log['ego'].append(self.x.detach().cpu()); self.log['obj'].append(self.o.detach().cpu().clone())
        self.log['u'].append(u.detach().cpu())
        self.log['clear'].append(self.clearance().cpu()); self.log['ttc'].append(self.ttc().cpu())
        self.log['risk'].append(self.ego_risk().cpu())
        vt, yt = self.targets(); self.log['vtar'].append(vt.cpu()); self.log['ytar'].append(yt.cpu())

    # ---------------- sensing ----------------
    def grid_xy(self):
        gx = self.x[:, 0:1] + XC.to(DEV)[None]          # B,GX
        gy = YC.to(DEV)[None].expand(self.B, GY)         # B,GY
        return gx, gy

    def gt_field(self, objs=None):
        """object risk field [B,GX,GY] in [0,1], velocity field [B,2,GX,GY] (m/s)."""
        o = self.o if objs is None else objs
        return field_from_objects(o, self.x[:, 0])

    def _unused_gt(self, o):
        if True:
            B = o.shape[0]
            gx, gy = self.grid_xy()
            dx = gx[:, None, :, None] - o[:, :, None, None, 0]
        dy = gy[:, None, None, :] - o[:, :, None, None, 1]
        ex = (dx.abs() - 0.5 * o[:, :, 4, None, None]).clamp(min=0)
        ey = (dy.abs() - 0.5 * o[:, :, 5, None, None]).clamp(min=0)
        r = torch.exp(-0.5 * (ex / 1.6) ** 2 - 0.5 * (ey / 0.55) ** 2) * o[:, :, 6, None, None]
        R = 1 - torch.prod(1 - r, 1)
        w = r / (r.sum(1, keepdim=True) + 1e-6)
        vx = (w * o[:, :, 2, None, None]).sum(1); vy = (w * o[:, :, 3, None, None]).sum(1)
        m = (R > 0.05).float()
        return R, torch.stack([vx * m, vy * m], 1)

    @staticmethod
    def road_field(B):
        yy = YC.to(DEV)
        rr = torch.exp(-(ROAD_HALF - yy.abs()).clamp(min=0) / 0.35)
        rr = torch.where(yy.abs() > ROAD_HALF, torch.ones_like(rr), rr)
        return rr[None, None, :].expand(B, GX, GY)

    def ego_risk(self):
        R, _ = self.gt_field()
        Rt = 1 - (1 - R) * (1 - self.road_field(self.B))
        # sample at ego position (x_rel = 0) -> row index of 0
        gxn = torch.zeros(self.B, 1, 1, 2, device=DEV)
        gxn[..., 0] = to_norm(self.x[:, 1], Y0, Y1)[:, None, None]
        gxn[..., 1] = to_norm(torch.zeros(self.B, device=DEV), X0, X1)[:, None, None]
        return F.grid_sample(Rt[:, None], gxn, align_corners=False)[:, 0, 0, 0]

    def observe(self):
        """Multimodal observation: obs [B,6,GX,GY] and radar list [B,K,6] (x_rel,y,vx,vy,valid,age)."""
        s = self.s; B = self.B; o = self.o
        gx, gy = self.grid_xy()
        dx = gx[:, None, :, None] - o[:, :, None, None, 0]
        dy = gy[:, None, None, :] - o[:, :, None, None, 1]
        occ = torch.sigmoid((0.5 * o[:, :, 4, None, None] - dx.abs()) / 0.45) * \
            torch.sigmoid((0.5 * o[:, :, 5, None, None] - dy.abs()) / 0.25) * o[:, :, 6, None, None]
        cam = occ.amax(1)
        xr = XC.to(DEV)[None, :, None]
        cam = cam * torch.exp(-xr.clamp(min=0) / s.fog[:, None, None])
        cam = cam + s.cam_sig[:, None, None] * torch.randn_like(cam)
        sp = torch.rand_like(cam) < s.speckle[:, None, None]
        cam = torch.where(sp, 0.3 + 0.5 * torch.rand_like(cam), cam).clamp(0, 1)
        # injected camera fault: frozen frame after t_fault
        cf = (s.fault == 1) & (self.t >= s.t_fault)
        if cf.any():
            if self.cam_stuck is None:
                self.cam_stuck = cam.clone()
            cam = torch.where(cf[:, None, None], self.cam_stuck, cam)
        else:
            self.cam_stuck = cam.clone()
        lanes = torch.zeros(B, GX, GY, device=DEV)
        for yl in (-5.4, -1.8, 1.8, 5.4):
            lanes = lanes + torch.exp(-0.5 * ((gy[:, None, :] - yl) / 0.25) ** 2).expand(B, GX, GY)
        # radar
        pd = torch.where(o[:, :, 7] == 0, 0.95, torch.where(o[:, :, 7] == 1, s.static_pd[:, None], 0.5 + 0 * s.static_pd[:, None]))
        pd = pd * (1 - s.radar_drop[:, None])
        det = (torch.rand(B, K_OBJ, device=DEV) < pd) & (o[:, :, 6] > 0.5)
        rel = (o[:, :, 0] - self.x[:, 0:1])
        det &= (rel > X0) & (rel < X1)
        rx = rel + s.radar_pos[:, None] * torch.randn(B, K_OBJ, device=DEV)
        ry = o[:, :, 1] + 0.5 * s.radar_pos[:, None] * torch.randn(B, K_OBJ, device=DEV)
        rvx = o[:, :, 2] + 0.3 * torch.randn(B, K_OBJ, device=DEV)
        rvy = o[:, :, 3] + 0.2 * torch.randn(B, K_OBJ, device=DEV)
        detf = det.float()
        blob = torch.exp(-0.5 * ((XC.to(DEV)[None, None, :, None] - rx[:, :, None, None]) / 1.3) ** 2
                         - 0.5 * ((gy[:, None, None, :] - ry[:, :, None, None]) / 0.6) ** 2) * detf[:, :, None, None]
        rocc = blob.amax(1)
        wsum = blob.sum(1) + 1e-6
        rvxm = (blob * rvx[:, :, None, None]).sum(1) / wsum * (rocc > 0.05).float()
        rvym = (blob * rvy[:, :, None, None]).sum(1) / wsum * (rocc > 0.05).float()
        egop = (self.x[:, 3] / 20.0)[:, None, None].expand(B, GX, GY)
        obs = torch.stack([cam, lanes, rocc, rvxm / 20.0, rvym / 5.0, egop], 1)
        rlist = torch.stack([rx, ry, rvx, rvy, detf, torch.zeros_like(rx)], -1)
        return obs, rlist

    def imu(self):
        """IMU: (dvx, dvy, dr) with noise."""
        if not hasattr(self, 'acc'):
            self.acc = torch.zeros(self.B, 3, device=DEV)
        n = torch.tensor([0.08, 0.08, 0.01], device=DEV)
        return self.acc + n * torch.randn_like(self.acc)

    def state_meas(self):
        """ego proprioceptive measurement with small noise."""
        n = torch.tensor([0.05, 0.05, 0.002, 0.05, 0.02, 0.003, 0.05, 0.002], device=DEV)
        return self.x + n * torch.randn_like(self.x)


def episode_metrics(env, log=None):
    """Summary metrics per episode from recorded logs (env.record must be True)."""
    L = env.log
    ego = torch.stack(L['ego'], 0)            # T,B,8
    u = torch.stack(L['u'], 0)
    clr = torch.stack(L['clear'], 0); ttc = torch.stack(L['ttc'], 0); risk = torch.stack(L['risk'], 0)
    vt = torch.stack(L['vtar'], 0); yt = torch.stack(L['ytar'], 0)
    T, B = ego.shape[:2]
    alive = torch.ones(T, B, dtype=torch.bool)
    coll = env.collided.cpu(); off = env.offroad.cpu()
    dist = ego[-1, :, 0] - ego[0, :, 0]
    acc_long = torch.diff(ego[:, :, 3], dim=0) / DT
    alat = ego[:, :, 3] * ego[:, :, 5]
    jerk_l = torch.diff(acc_long, dim=0) / DT
    jerk_y = torch.diff(alat, dim=0) / DT
    vt_err = (ego[:, :, 3] - vt).abs()
    task_ok = torch.ones(B, dtype=torch.bool)
    lane_ok = torch.isnan(yt[-1]) | ((ego[-1, :, 1] - torch.nan_to_num(yt[-1])).abs() < 1.2)
    last = int(4.0 / DT)
    has_task = (env.s.t_switch < T_EP).cpu()
    spd_ok = (vt_err[-last:].mean(0) < 2.0) | ~has_task
    task_ok = lane_ok & spd_ok
    prog_ok = dist > 0.6 * 16.0 * 12.0
    succ = (~coll) & (~off) & task_ok & prog_ok
    km = (dist / 1000.0).clamp(min=1e-3)
    m = dict(
        success=succ.float(), collision=coll.float(), offroad=off.float(),
        min_clear=clr.amin(0), min_ttc=ttc.amin(0), risk_exp=(risk.sum(0) * DT),
        avg_speed=dist / T_EP, rms_jerk=torch.sqrt((jerk_l ** 2).mean(0) + (jerk_y ** 2).mean(0)),
        peak_alat=alat.abs().amax(0), energy=env.energy.cpu() / km * 100.0,
        speed_err=vt_err.mean(0), task_ok=task_ok.float(),
        viol=(risk > 0.5).float().mean(0),
    )
    return {k: v.numpy().tolist() for k, v in m.items()}


def field_from_objects(o, ego_x):
    """analytic object risk field (inflated occupancy, dimensionless in [0,1]) and velocity field (m/s)
    on the ego-anchored grid."""
    B = o.shape[0]
    gx = ego_x[:, None] + XC.to(o.device)[None]
    gy = YC.to(o.device)[None].expand(B, GY)
    dx = gx[:, None, :, None] - o[:, :, None, None, 0]
    dy = gy[:, None, None, :] - o[:, :, None, None, 1]
    ex = (dx.abs() - 0.5 * o[:, :, 4, None, None]).clamp(min=0)
    ey = (dy.abs() - 0.5 * o[:, :, 5, None, None]).clamp(min=0)
    r = torch.exp(-0.5 * (ex / 1.6) ** 2 - 0.5 * (ey / 0.55) ** 2) * o[:, :, 6, None, None]
    R = 1 - torch.prod(1 - r, 1)
    w = r / (r.sum(1, keepdim=True) + 1e-6)
    vx = (w * o[:, :, 2, None, None]).sum(1); vy = (w * o[:, :, 3, None, None]).sum(1)
    m = (R > 0.05).float()
    return R, torch.stack([vx * m, vy * m], 1)
