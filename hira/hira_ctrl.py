"""HIRA-MPC: four-layer hierarchical interpretable risk-field MPC with layer-wise
multi-rate parameter management (frozen / test-time calibrated / online-adapted)."""
import time
import torch
import torch.nn.functional as F
from .common import *
from .models import splat
from .ctrl_common import *

DEFAULT = dict(field='learned', transport='full', corridor=True, adapt=True, tta=True, cbf=True,
               enc_every=2, plan_every=4, mpc_every=1, tta_every=20, event=True,
               theta_c=0.40, theta_s=0.50, lam=0.995, privileged=False, fault_pred=False,
               lat_p0=1.0, lat_pmax=1.0, lat_exc=0.006, lat_amax=0.04, lat_axmax=1.5, lcb_beta=2.0)


class HIRA:
    name = 'HIRA-MPC'

    def __init__(self, B, enc=None, trans=None, cfg=None):
        self.cfg = dict(DEFAULT); self.cfg.update(cfg or {})
        self.B = B; self.enc = enc; self.trans = trans
        c = self.cfg
        self.arx = ARX(B, lam=c['lam'])
        self.lat = LatAdapt(B, enable=c['adapt'], p0=c.get('lat_p0', 0.01), pmax=c.get('lat_pmax', 0.2), exc=c.get('lat_exc', 0.006), lam=c.get('lat_lam', 0.99), amax=c.get('lat_amax', 1e3), axmax=c.get('lat_axmax', 1e3))
        self.k = 0
        self.Robj = torch.zeros(B, GX, GY, device=DEV); self.Vf = torch.zeros(B, 2, GX, GY, device=DEV)
        self.enc_x = torch.zeros(B, device=DEV); self.enc_t = 0.0
        self.pl = None; self.pl_t = 0.0; self.pl_x = torch.zeros(B, device=DEV); self.Rseq = None
        self.ulat = torch.zeros(B, NM, device=DEV); self.ulon = torch.zeros(B, NM, device=DEV)
        self.u_last = torch.zeros(B, 2, device=DEV)
        # healthy reference models for the actuation residual r3 (analytical redundancy, never adapted)
        self.th_ref = self.arx.th.clone(); self.d_prev = None; self.r3f = torch.zeros(B, device=DEV)
        self.tracker = Tracker(B) if c['field'] == 'objlist' else None
        self.timing = {'L1': [], 'L2': [], 'L3': [], 'L4': [], 'AD': [], 'TTA': []}
        self.resid = {'r1': [], 'r2': [], 'r3': []}
        self.mu_log = []; self.g_log = []; self.fieldlog = []
        self.prev_pred = None
        if enc is not None:
            enc.reset_tta()
            self.tg = [torch.zeros(B, 6, device=DEV, requires_grad=True) for _ in range(3)]
            self.tta_opt = torch.optim.Adam(self.tg, lr=0.03)
        self.r2_last = torch.zeros(B, device=DEV)
        self.r1_last = torch.zeros(B, device=DEV)

    # --------------------------------------------------------------- helpers
    def _sync(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _true_arx(self, env):
        s = env.s; al = DT / s.tau_a
        th = torch.zeros(self.B, 7, device=DEV)
        th[:, 0] = 1 - al
        g = 1.0 / s.mass
        for j in range(4):
            th[:, 1 + j] = torch.where(s.delay - 1 == j, al * g, torch.zeros_like(al))
        th[:, 5] = -al * V['cd'] * 100 / (V['m0'] * s.mass); th[:, 6] = -al * V['crr'] * G
        return th

    def predict_seq(self, R, Vf):
        """L2 latent-space prediction: physics transport (+ learned residual) at planner nodes."""
        c = self.cfg
        seq = [R]
        Vuse = -Vf if c['fault_pred'] else Vf
        for h in range(1, PH + 1):
            if c['transport'] == 'static':
                Rh = R
            else:
                Rh = splat(R, Vuse, h * PDT)
                if c['transport'] == 'full' and self.trans is not None:
                    Rh = self.trans(Rh, R, Vuse, h)
            seq.append(Rh)
        return torch.stack(seq, 1)

    # --------------------------------------------------------------- main
    @torch.no_grad()
    def act(self, obs, rlist, xs, imu, vt, yt, env):
        c = self.cfg; B = self.B; k = self.k; t = env.t
        alive = ~env.done
        # ---------- online adaptation (20 Hz): RLS on longitudinal ARX and stiffness scale
        self._sync(); t0 = time.perf_counter()
        if c['privileged']:
            if k == 0:
                self.arx.th = self._true_arx(env)
            mu_hat = env.s.mu.clone(); gdc = 1.0 / env.s.mass
            self.lat.k = env.s.mu / V['mu0']
        else:
            pred_a = (self.arx.phi_prev * self.arx.th).sum(1) if self.arx.phi_prev is not None else torch.zeros(B, device=DEV)
            gdc0 = self.arx.dc_gain()
            mu0 = self.lat.mu(gdc0)
            unsat = (imu[:, 0].abs() < 0.7 * mu0 * G) & alive
            self.arx.update(imu[:, 0], xs[:, 3], unsat, enable=c['adapt'])
            self.lat.update(xs, imu, gdc0, pred_a, alive)
            gdc = self.arx.dc_gain()
            mu_hat = self.lat.mu(gdc) if c['adapt'] else torch.full((B,), V['mu0'], device=DEV)
            if not c['adapt']:
                gdc = torch.ones(B, device=DEV)
        self.mu_hat = mu_hat; self.gdc = gdc
        self.mu_lcb = self.lat.mu_lcb(gdc, beta=c.get('lcb_beta', 2.0)) if (c['adapt'] and not c['privileged']) else mu_hat
        self.mu_log.append(mu_hat.cpu()); self.g_log.append(gdc.cpu())
        self._sync(); self.timing['AD'].append(time.perf_counter() - t0)
        # r3: longitudinal error of the nominal ARX model + one-step error of the nominal steering-actuator model
        e_lon = imu[:, 0] - (self.arx.phi_prev * self.th_ref).sum(1) if self.arx.phi_prev is not None else torch.zeros(B, device=DEV)
        if self.d_prev is None:
            e_lat = torch.zeros(B, device=DEV)
        else:
            d_hat = self.d_prev + ((self.u_last[:, 1] - self.d_prev) / V['tau_d']).clamp(-V['drate'], V['drate']) * DT
            e_lat = (xs[:, 7] - d_hat).abs()
        self.d_prev = xs[:, 7].clone()
        a_f = DT / 0.5
        self.r3f = (1 - a_f) * self.r3f + a_f * (e_lon.abs() + 20.0 * e_lat) * alive.float()
        r3 = self.r3f
        # ---------- L1 perception encoding (10 Hz)
        if k % c['enc_every'] == 0:
            self._sync(); t0 = time.perf_counter()
            if c['field'] == 'gt' or c['privileged']:
                R, Vf = env.gt_field()
            elif c['field'] == 'objlist':
                camdet = camera_detections(obs[:, 0])
                T = self.tracker.step(xs[:, 0], rlist, camdet)
                R, Vf = field_from_tracks(T, xs[:, 0])
            else:
                R, Vf, _ = self.enc(obs, *self.tg)
            # residual r2: one-step transport consistency (shifted into current grid)
            if self.prev_pred is not None:
                shift = xs[:, 0] - self.enc_x
                g = torch.stack([to_norm(YC.to(DEV)[None, None].expand(B, GX, GY), Y0, Y1),
                                 to_norm(XC.to(DEV)[None, :, None] + shift[:, None, None], X0, X1).expand(B, GX, GY)], -1)
                Pp = F.grid_sample(self.prev_pred[:, None], g, align_corners=False, padding_mode='border')[:, 0]
                self.r2_last = (Pp - R).abs().mean((1, 2)) * 10
            # residual r1: perception vs independent radar modality at radar returns
            rad = obs[:, 2]
            m = (rad > 0.5).float()
            self.r1_last = ((1 - R) * m).sum((1, 2)) / (m.sum((1, 2)) + 1.0)
            if c.get('fuse', True) and self.prev_pred is not None:
                # predict-correct fusion of the encoded field with the one-step transported prior
                shift = xs[:, 0] - self.enc_x
                g = torch.stack([to_norm(YC.to(DEV)[None, None].expand(B, GX, GY), Y0, Y1),
                                 to_norm(XC.to(DEV)[None, :, None] + shift[:, None, None], X0, X1).expand(B, GX, GY)], -1)
                Pp = F.grid_sample(self.prev_pred[:, None], g, align_corners=False, padding_mode='border')[:, 0]
                Vp = F.grid_sample(self.Vf, g, align_corners=False, padding_mode='border')
                a_f = c.get('alpha', 0.65)
                self.innov = (R - Pp).clamp(min=0)
                Rf = a_f * R + (1 - a_f) * Pp
                # asymmetric (risk-conservative) correction: newly appearing risk is accepted at once,
                # vanishing risk decays through the transported prior
                R = torch.maximum(R, Rf) if c.get('asym', True) else Rf
                Vf = torch.where((R > 0.05)[:, None], a_f * Vf + (1 - a_f) * Vp, Vf)
            self.Robj, self.Vf = R, Vf
            if c.get('log_field', False):
                Rg, Vg = env.gt_field()
                mae = (R - Rg).abs().mean((1, 2))
                inter = ((R > 0.5) & (Rg > 0.5)).float().sum((1, 2)); uni = ((R > 0.5) | (Rg > 0.5)).float().sum((1, 2))
                mv = (Rg > 0.3).float()
                vmae = ((Vf - Vg).abs().sum(1) * mv).sum((1, 2)) / (mv.sum((1, 2)) + 1)
                self.fieldlog.append(torch.stack([mae, inter / (uni + 1e-6), vmae, torch.full_like(mae, t)], 1).cpu())
            self.enc_x = xs[:, 0].clone(); self.enc_t = t
            Vuse = -Vf if c['fault_pred'] else Vf
            pp = splat(R, Vuse, c['enc_every'] * DT)
            if c['transport'] == 'full' and self.trans is not None:
                pp = self.trans(pp, R, Vuse, c['enc_every'] * DT / PDT)
            self.prev_pred = pp
            self._sync(); self.timing['L1'].append(time.perf_counter() - t0)
        self.resid['r1'].append(self.r1_last.cpu()); self.resid['r2'].append(self.r2_last.cpu()); self.resid['r3'].append(r3.cpu())
        # ---------- test-time calibration of L1 (1 Hz)
        if c['tta'] and c['field'] == 'learned' and not c['privileged'] and k > 0 and k % c['tta_every'] == 0:
            self._sync(); t0 = time.perf_counter()
            self._tta(obs, rlist, xs)
            self._sync(); self.timing['TTA'].append(time.perf_counter() - t0)
        # ---------- L2 latent prediction + planning (5 Hz + boundary-change event)
        Rtot_now = combine(self.Robj, B)
        need = (self.pl is None) or (k % c['plan_every'] == 0)
        if (not need) and c['event'] and self.pl is not None and k % c['enc_every'] == 0:
            tq = (t - self.pl_t) + torch.zeros(B, 1, device=DEV)
            xr, yr, _ = interp_plan(self.pl, tq + torch.linspace(0, 2.0, 9, device=DEV)[None])
            if getattr(self, 'innov', None) is not None:
                # boundary-change event: large innovation of the risk field along the planned path
                rr = sample_field(self.innov[:, None], (xr + self.pl_x[:, None] - xs[:, :1]), yr)[:, 0]
                need = bool((rr.amax(1) > c.get('event_thr', 0.45)).any())
        if need:
            self._sync(); t0 = time.perf_counter()
            Rseq = self.predict_seq(self.Robj, self.Vf)
            Rseq = combine(Rseq.view(-1, GX, GY), B * (PH + 1)).view(B, PH + 1, GX, GY)
            # shift grid so that it is anchored at current ego x (encoding may be one step old)
            dsh = xs[:, 0] - self.enc_x
            if dsh.abs().max() > 1e-3:
                g = torch.stack([to_norm(YC.to(DEV)[None, None].expand(B, GX, GY), Y0, Y1),
                                 to_norm(XC.to(DEV)[None, :, None] + dsh[:, None, None], X0, X1).expand(B, GX, GY)], -1)
                Rseq = F.grid_sample(Rseq, g, align_corners=False, padding_mode='border')
            prev = self.pl['yf'] if self.pl is not None else None
            pa = self.pl['a'] if self.pl is not None else None
            mu_pl = self.mu_lcb if c.get('robust_plan', False) else mu_hat
            self.pl = plan(Rseq, xs[:, 1], xs[:, 3], vt, yt, mu_pl, prev, w=c.get('pw', None), prev_a=pa)
            self.nplan = getattr(self, 'nplan', 0) + 1
            if prev is not None:
                self.nswitch = getattr(self, 'nswitch', 0) + float(((self.pl['yf'] - prev).abs() > 0.5).float().mean())
            self.pl_t = t; self.pl_x = xs[:, 0].clone(); self.Rseq = Rseq
            self._sync(); self.timing['L2'].append(time.perf_counter() - t0)
        # ---------- L3 corridor-constrained tracking MPC (20 Hz)
        if k % c['mpc_every'] == 0:
            self._sync(); t0 = time.perf_counter()
            tq = (t - self.pl_t) + DT * torch.arange(1, NM + 1, device=DEV)[None].expand(B, NM)
            xr, yr, vr = interp_plan(self.pl, tq)
            xr_rel = xr - (xs[:, :1] - self.pl_x[:, None])
            dxr = torch.gradient(xr, dim=1)[0].clamp(min=0.05); dyr = torch.gradient(yr, dim=1)[0]
            psir = torch.atan2(dyr, dxr)
            if c['corridor']:
                lo, hi = corridor(self.Rseq, xr - 0.0, yr, tq, c['theta_c'])
                # free distance along the plan in the current field -> speed bound
                xp = self.pl['x'] - (xs[:, :1] - self.pl_x[:, None]); yp = self.pl['y']
                d, vo = free_distance(self.Robj, self.Vf, xp, yp, c['theta_s'])
                bmax = torch.minimum(0.85 * (self.mu_lcb if not c['privileged'] else mu_hat) * G, 7.5 * gdc)
                vmax = torch.sqrt(vo ** 2 + 2 * bmax * (d - 2.0 - xs[:, 3] * self.arx.tau()).clamp(min=0))
                vmax = vmax[:, None].expand(B, NM)
            else:
                lo = yr - 5; hi = yr + 5; vmax = torch.full((B, NM), 40.0, device=DEV)
            sref = xr - xs[:, :1] + 0 * xr
            sref = (xr - (xs[:, :1] - self.pl_x[:, None])) - 0.0
            uw = torch.cat([self.ulat[:, 1:], self.ulat[:, -1:]], 1)
            self.ulat = lateral_mpc(xs, yr, psir, lo, hi, self.lat.k * gdc if c['adapt'] or c['privileged'] else torch.ones(B, device=DEV),
                                    mu_hat, self.u_last[:, 1], uw, corridor_on=c['corridor'])
            uw = torch.cat([self.ulon[:, 1:], self.ulon[:, -1:]], 1)
            sref_rel = sref - 0.0
            self.ulon = long_mpc(self.arx, imu[:, 0], xs[:, 3], sref_rel - 0 * sref_rel, vr, torch.minimum(vmax, vr + 3.0),
                                 mu_hat, uw)
            self._sync(); self.timing['L3'].append(time.perf_counter() - t0)
        j = k % c['mpc_every']
        u = torch.stack([self.ulon[:, j], self.ulat[:, j]], 1)
        # ---------- L4 real-time safety filter on the measured field (20 Hz)
        if c['cbf']:
            self._sync(); t0 = time.perf_counter()
            Rn = splat(self.Robj, self.Vf, t - self.enc_t + DT) if (t - self.enc_t) > 1e-6 else self.Robj
            if (xs[:, 0] - self.enc_x).abs().max() > 1e-3:
                dsh = xs[:, 0] - self.enc_x
                g = torch.stack([to_norm(YC.to(DEV)[None, None].expand(B, GX, GY), Y0, Y1),
                                 to_norm(XC.to(DEV)[None, :, None] + dsh[:, None, None], X0, X1).expand(B, GX, GY)], -1)
                Rn = F.grid_sample(Rn[:, None], g, align_corners=False, padding_mode='border')[:, 0]
            a_phys = u[:, 0] * gdc
            mu_s = self.mu_lcb if not c['privileged'] else mu_hat
            a_f, dlo, dhi, h = cbf_filter(a_phys, xs, Rn, self.Vf, mu_s, gdc, self.arx.tau(), theta=c['theta_s'])
            u = torch.stack([a_f / gdc, u[:, 1].clamp(dlo, dhi)], 1)
            self._sync(); self.timing['L4'].append(time.perf_counter() - t0)
        else:
            u = torch.stack([u[:, 0], u[:, 1]], 1)
        u[:, 0] = u[:, 0].clamp(V['amin'], V['amax']); u[:, 1] = u[:, 1].clamp(-V['dmax'], V['dmax'])
        self.arx.push(u[:, 0], imu[:, 0], xs[:, 3])
        self.u_last = u
        self.k += 1
        return u

    def _tta(self, obs, rlist, xs):
        """self-supervised test-time calibration: radar-anchor + temporal-consistency losses."""
        enc = self.enc
        c_neg = self.cfg.get('tta_cneg', 0.06)
        with torch.enable_grad():
            for _ in range(3):
                R, Vf, lg = enc(obs, *self.tg)
                rad = obs[:, 2]
                pos = (rad > 0.5).float()
                # cross-modal consensus negatives: no radar return AND weak camera evidence AND empty prior
                camn = (obs[:, 0] < c_neg)
                neg = ((rad < 0.02) & camn & (self.prev_pred.detach() < 0.05)).float() if self.prev_pred is not None else ((rad < 0.02) & camn).float()
                lpos = (F.binary_cross_entropy(R.clamp(1e-4, 1 - 1e-4), torch.ones_like(R), reduction='none') * pos).sum() / (pos.sum() + 1)
                lneg = (F.binary_cross_entropy(R.clamp(1e-4, 1 - 1e-4), torch.zeros_like(R), reduction='none') * neg).sum() / (neg.sum() + 1)
                ltmp = ((R - self.prev_pred.detach()) ** 2).mean() if self.prev_pred is not None else 0.0
                reg = sum((p ** 2).sum() for p in self.tg) / self.B
                loss = lpos + self.cfg.get('tta_wneg', 0.1) * lneg + self.cfg.get('tta_wtmp', 0.2) * ltmp + 0.05 * reg
                self.tta_opt.zero_grad(); loss.backward(); self.tta_opt.step()
                for p in self.tg:
                    p.data.clamp_(-1.0, 1.0)
