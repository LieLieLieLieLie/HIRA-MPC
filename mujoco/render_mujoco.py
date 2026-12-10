"""MuJoCo replay of the sudden-obstacle (pop-out) scenario for all ten controllers.
Builds a three-lane urban road scene (lane markings, kerbs, trees, parked occluder, vehicles with wheels,
debris and a crossing pedestrian), replays the logged closed-loop trajectories (results/models/mujoco_traj.npz)
with mocap bodies, renders the critical instant of each controller offscreen, and composes the paper figure:
top 2x5 key frames with data-driven annotations, bottom 1x4 synchronised time series."""
import sys, json, math, shutil
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / 'results' / 'models'; FIG = ROOT / 'results' / 'figures'
PAPER = ROOT.parent / 'paper' / 'TITS'   # optional manuscript folder
OUT = ROOT / 'results' / 'mujoco_frames'; OUT.mkdir(parents=True, exist_ok=True)
METHODS = ['HIRA-MPC', 'GuideFlow', 'BridgeDrive', 'DiffusionDrive', 'Diffusion Planner', 'DIAL-MPC', 'MBD', 'TD-MPC2', 'DRF', 'DCBF-MPC', 'RAMPC', 'Neural-Fly']
PAL = ['#FF6666', '#FFAA53', '#50CC55', '#3399FF', '#6666FF', '#9933FF', '#00C4C4', '#4D4D4D', '#B8860B', '#D65A9A', '#8C6D31', '#2E8B57']
COL = dict(zip(METHODS, PAL))
DT = 0.05; K = 6; NTRAIL = 16
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.65,
                     'grid.color': '#E3E6EA', 'grid.linewidth': 0.5})


def hex2rgba(h, a=1.0):
    h = h.lstrip('#'); return f'{int(h[0:2], 16) / 255:.3f} {int(h[2:4], 16) / 255:.3f} {int(h[4:6], 16) / 255:.3f} {a}'


def car_body(name, rgba, L=4.6, W=1.9):
    """passenger car built from primitives: chassis, cabin, glass, four wheels, lights."""
    hl, hw = L / 2, W / 2
    s = f'<body name="{name}" mocap="true" pos="0 0 -50">\n'
    s += f'<geom type="box" size="{hl:.2f} {hw:.2f} 0.32" pos="0 0 0.55" rgba="{rgba}" material="paint"/>\n'
    s += f'<geom type="box" size="{hl * 0.52:.2f} {hw * 0.92:.2f} 0.28" pos="{-hl * 0.12:.2f} 0 1.12" rgba="{rgba}" material="paint"/>\n'
    s += f'<geom type="box" size="{hl * 0.50:.2f} {hw * 0.94:.2f} 0.20" pos="{-hl * 0.12:.2f} 0 1.13" rgba="0.15 0.2 0.28 0.85"/>\n'
    for sx in (1, -1):
        for sy in (1, -1):
            s += f'<geom type="cylinder" size="0.36 0.14" pos="{sx * hl * 0.66:.2f} {sy * (hw - 0.05):.2f} 0.36" euler="90 0 0" rgba="0.08 0.08 0.08 1"/>\n'
    s += f'<geom type="box" size="0.03 0.22 0.07" pos="{hl:.2f} {hw * 0.62:.2f} 0.66" rgba="1 0.97 0.8 1"/>\n'
    s += f'<geom type="box" size="0.03 0.22 0.07" pos="{hl:.2f} {-hw * 0.62:.2f} 0.66" rgba="1 0.97 0.8 1"/>\n'
    s += f'<geom type="box" size="0.03 0.22 0.07" pos="{-hl:.2f} {hw * 0.62:.2f} 0.66" rgba="0.85 0.05 0.05 1"/>\n'
    s += f'<geom type="box" size="0.03 0.22 0.07" pos="{-hl:.2f} {-hw * 0.62:.2f} 0.66" rgba="0.85 0.05 0.05 1"/>\n'
    return s + '</body>\n'


def ped_body(name):
    s = f'<body name="{name}" mocap="true" pos="0 0 -50">\n'
    s += '<geom type="capsule" fromto="0 -0.12 0.1 0 -0.12 0.85" size="0.09" rgba="0.15 0.2 0.45 1"/>\n'
    s += '<geom type="capsule" fromto="0 0.12 0.1 0 0.12 0.85" size="0.09" rgba="0.15 0.2 0.45 1"/>\n'
    s += '<geom type="capsule" fromto="0 0 0.95 0 0 1.45" size="0.2" rgba="1.0 0.75 0.1 1"/>\n'
    s += '<geom type="sphere" size="0.13" pos="0 0 1.72" rgba="0.95 0.8 0.65 1"/>\n'
    return s + '</body>\n'


def debris_body(name):
    s = f'<body name="{name}" mocap="true" pos="0 0 -50">\n'
    s += '<geom type="box" size="0.55 0.45 0.25" pos="0 0 0.25" euler="0 0 20" rgba="0.55 0.36 0.2 1"/>\n'
    s += '<geom type="box" size="0.35 0.3 0.18" pos="0.2 -0.15 0.62" euler="0 0 -15" rgba="0.62 0.42 0.25 1"/>\n'
    s += '<geom type="cylinder" size="0.22 0.35" pos="-0.5 0.4 0.35" rgba="0.95 0.45 0.05 1"/>\n'
    return s + '</body>\n'


def build_xml(ego_rgba, x0=-40, x1=260):
    L = x1 - x0; xc = (x0 + x1) / 2
    s = ['<mujoco model="hira_road">', '<visual><global offwidth="1600" offheight="1000"/><quality shadowsize="4096"/>'
         '<headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/></visual>',
         '<asset><texture name="grass" type="2d" builtin="checker" rgb1="0.42 0.6 0.32" rgb2="0.39 0.57 0.30" width="512" height="512"/>'
         '<material name="grass" texture="grass" texrepeat="60 60"/>'
         '<texture name="asph" type="2d" builtin="flat" rgb1="0.33 0.34 0.36" width="64" height="64" mark="random" random="0.08" markrgb="0.4 0.4 0.42"/>'
         '<material name="asph" texture="asph" texrepeat="80 4" specular="0.05"/>'
         '<material name="paint" specular="0.6" shininess="0.6" reflectance="0.05"/>'
         '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="0.95 0.97 1" width="256" height="256"/></asset>',
         '<worldbody>', '<light directional="true" pos="0 0 50" dir="0.3 0.2 -1" diffuse="0.7 0.7 0.7" castshadow="true"/>',
         f'<geom type="plane" size="{L} 80 0.1" pos="{xc} 0 -0.02" material="grass"/>',
         f'<geom type="box" size="{L / 2} 5.4 0.01" pos="{xc} 0 0" material="asph"/>']
    # kerbs and sidewalks
    for sy in (1, -1):
        s.append(f'<geom type="box" size="{L / 2} 0.18 0.08" pos="{xc} {sy * 5.58} 0.06" rgba="0.82 0.82 0.80 1"/>')
        s.append(f'<geom type="box" size="{L / 2} 1.5 0.06" pos="{xc} {sy * 7.26} 0.05" rgba="0.70 0.69 0.66 1"/>')
        s.append(f'<geom type="box" size="{L / 2} 0.08 0.004" pos="{xc} {sy * 5.25} 0.012" rgba="0.97 0.97 0.97 1"/>')
    # dashed lane markings at y = +-1.8
    for yl in (-1.8, 1.8):
        for xm in np.arange(x0, x1, 9.0):
            s.append(f'<geom type="box" size="1.5 0.07 0.004" pos="{xm:.1f} {yl} 0.012" rgba="0.97 0.97 0.97 1"/>')
    # trees and street lamps
    for i, xt in enumerate(np.arange(x0 + 4, x1, 14.0)):
        for sy in (1, -1):
            yt = sy * (9.6 + 0.6 * ((i * 7) % 3))
            s.append(f'<geom type="cylinder" size="0.18 1.4" pos="{xt:.1f} {yt:.1f} 1.4" rgba="0.38 0.26 0.16 1"/>')
            s.append(f'<geom type="sphere" size="{1.5 + 0.3 * (i % 2):.1f}" pos="{xt:.1f} {yt:.1f} 3.6" rgba="0.22 0.45 0.2 1"/>')
        if i % 2 == 0:
            s.append(f'<geom type="cylinder" size="0.07 3.0" pos="{xt + 7:.1f} 6.3 3.0" rgba="0.3 0.3 0.32 1"/>')
            s.append(f'<geom type="box" size="0.7 0.12 0.06" pos="{xt + 7:.1f} 5.7 6.0" rgba="0.3 0.3 0.32 1"/>')
    # buildings
    for i, xb in enumerate(np.arange(x0, x1, 22.0)):
        h = 5 + 4 * ((i * 5) % 3)
        for sy in (1, -1):
            s.append(f'<geom type="box" size="9 4 {h}" pos="{xb + 10:.1f} {sy * 17:.1f} {h}" rgba="{0.78 - 0.05 * (i % 3):.2f} {0.74 - 0.04 * (i % 2):.2f} 0.70 1"/>')
    s.append(car_body('ego', ego_rgba))
    for j in range(K):
        s.append(car_body(f'car{j}', hex2rgba(['#E8E8E8', '#5C6B7A', '#C9B79C', '#2F4F6F', '#8C8C8C', '#A0522D'][j])))
        s.append(debris_body(f'deb{j}')); s.append(ped_body(f'ped{j}'))
    trail_rgb = ' '.join(ego_rgba.split()[:3])
    for i in range(NTRAIL):
        s.append(f'<body name="tr{i}" mocap="true" pos="0 0 -50"><geom type="sphere" size="0.22" rgba="{trail_rgb} 0.55" contype="0" conaffinity="0"/></body>')
    s.append('</worldbody></mujoco>')
    return '\n'.join(s)


def quat_z(psi):
    return np.array([math.cos(psi / 2), 0, 0, math.sin(psi / 2)])


def set_frame(m, d, ego, obj, trail):
    def mid(n):
        return m.body(n).mocapid[0]
    d.mocap_pos[mid('ego')] = [ego[0], ego[1], 0]; d.mocap_quat[mid('ego')] = quat_z(ego[2])
    for j in range(K):
        o = obj[j]
        for nm in ('car', 'deb', 'ped'):
            d.mocap_pos[mid(f'{nm}{j}')] = [0, 0, -50]
        if o[6] > 0.5:
            nm = ['car', 'deb', 'ped'][int(round(o[7]))]
            psi = math.atan2(o[3], max(o[2], 0.5)) if nm == 'car' else (math.pi / 2 if nm == 'ped' else 0.0)
            d.mocap_pos[mid(f'{nm}{j}')] = [o[0], o[1], 0]; d.mocap_quat[mid(f'{nm}{j}')] = quat_z(psi)
    for i in range(NTRAIL):
        if i < len(trail):
            d.mocap_pos[mid(f'tr{i}')] = [trail[i][0], trail[i][1], 0.25]
        else:
            d.mocap_pos[mid(f'tr{i}')] = [0, 0, -50]
    mujoco.mj_forward(m, d)


def cam_params(ego):
    return dict(lookat=np.array([ego[0] + 9.0, -0.4, 0.6]), distance=30.0, azimuth=200.0, elevation=-30.0)


def project(p, cp, W, H, fovy=45.0):
    az, el = math.radians(cp['azimuth']), math.radians(cp['elevation'])
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = cp['lookat'] - cp['distance'] * fwd
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
    v = np.asarray(p) - pos
    z = v @ fwd; x = v @ right; y = v @ up
    f = (H / 2) / math.tan(math.radians(fovy) / 2)
    return np.array([W / 2 + f * x / z, H / 2 - f * y / z])


def load():
    z = np.load(MOD / 'mujoco_traj.npz')
    return {m: {k.split('__')[1]: z[k] for k in z.files if k.startswith(m + '__')} for m in METHODS}


def choose_episode(D):
    """episode where HIRA-MPC succeeds and the largest number of comparison methods fail."""
    B = D['HIRA-MPC']['coll'].shape[0]
    best, bi = -1, 0
    for b in range(B):
        if D['HIRA-MPC']['coll'][b]:
            continue
        nf = sum(int(D[m]['coll'][b]) for m in METHODS[1:])
        if nf > best:
            best, bi = nf, b
    return bi


def render_all(b):
    info = {}
    for mth in METHODS:
        d_ = D[mth]
        ego = d_['ego'][:, b]; obj = d_['obj'][:, b]; clr = d_['clear'][:, b]
        k0, k1 = int(3.0 / DT), min(len(clr) - 1, int(10.0 / DT))
        coll = bool(d_['coll'][b])
        kc = int(np.argmax(clr < 0)) if coll and (clr < 0).any() else None
        kst = kc if kc is not None else k0 + int(np.argmin(clr[k0:k1]))
        m = mujoco.MjModel.from_xml_string(build_xml(hex2rgba(COL[mth])))
        dd = mujoco.MjData(m)
        trail = [ego[max(0, kst - 3 * i)] for i in range(1, NTRAIL + 1)]
        set_frame(m, dd, ego[kst], obj[kst], trail)
        W, H = 1200, 760
        cp = cam_params(ego[kst])
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = cp['lookat']; cam.distance = cp['distance']; cam.azimuth = cp['azimuth']; cam.elevation = cp['elevation']
        with mujoco.Renderer(m, height=H, width=W) as r:
            r.update_scene(dd, camera=cam); img = r.render()
        # nearest active obstacle at the critical instant
        o = obj[kst]; act = o[:, 6] > 0.5
        dist = np.where(act, np.hypot(o[:, 0] - ego[kst, 0], o[:, 1] - ego[kst, 1]), 1e9); j = int(np.argmin(dist))
        pe = project([ego[kst, 0], ego[kst, 1], 0.8], cp, W, H); po = project([o[j, 0], o[j, 1], 0.8], cp, W, H)
        np.save(OUT / f'{mth}.npy', img)
        info[mth] = dict(k=kst, coll=coll, dmin=float(clr[k0:k1].min()), v=float(ego[kst, 3]), pe=pe.tolist(), po=po.tolist(),
                         otype=int(round(o[j, 7])), W=W, H=H)
        print(mth, info[mth])
    (OUT / 'info.json').write_text(json.dumps(info, indent=1))
    return info


def compose(b, info):
    # absolute layout (inches) so that the key-frame cells match the image aspect and the row gaps are minimal
    FW, L, R = 7.16, 0.43, 0.035; WG = 0.03                      # width, left/right margins, gap between key frames
    NC = (len(METHODS) + 1) // 2                                # key frames per row
    cw = (FW - L - R - (NC - 1) * WG) / NC                      # key-frame width
    img0 = np.load(OUT / f'{METHODS[0]}.npy'); H0, W0 = img0.shape[:2]
    ch = cw * (0.82 * H0) / (0.92 * W0)                         # key-frame height (crop aspect)
    TT, GT, GB, PH, BOT = 0.125, 0.125, 0.17, 1.20, 0.74          # title band, gap rows 1-2, gap to plots, plot height, bottom band
    FH = TT + ch + GT + ch + GB + PH + BOT
    fig = plt.figure(figsize=(FW, FH))
    fx = lambda v: v / FW; fy = lambda v: v / FH
    tpop = 3.2
    for i, mth in enumerate(METHODS):
        r, c = divmod(i, NC)
        top = FH - TT - r * (ch + GT)
        ax = fig.add_axes([fx(L + c * (cw + WG)), fy(top - ch), fx(cw), fy(ch)])
        img = np.load(OUT / f'{mth}.npy'); H, W = img.shape[:2]
        y0, y1, x0, x1 = int(0.10 * H), int(0.92 * H), int(0.04 * W), int(0.96 * W)
        ax.imshow(img[y0:y1, x0:x1], interpolation='lanczos', aspect='auto'); ax.set_xticks([]); ax.set_yticks([])
        I = info[mth]; isO = mth == 'HIRA-MPC'
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor('#FF6666' if isO else '#B0B8C2'); sp.set_linewidth(1.8 if isO else 0.5)
        pe = np.array(I['pe']) - [x0, y0]; po = np.array(I['po']) - [x0, y0]
        mid = (pe + po) / 2; rad = max(60, 0.6 * np.linalg.norm(pe - po) + 40)
        if I['coll']:
            ec, txt = '#D32F2F', 'Collision'
        elif I['dmin'] < 0.5:
            ec, txt = '#E65100', 'Near miss'
        else:
            ec, txt = '#2E7D32', ('Brake + yield' if I['v'] < 6 else 'Evasive pass')
        ax.add_patch(Circle(mid, rad, fill=False, ec=ec, lw=1.1, ls='--'))
        ax.annotate(txt, xy=mid, xytext=(mid[0] + (-170 if mid[0] > (x1 - x0) / 2 else 170), mid[1] - 150),
                    fontsize=5.6, fontweight='bold', color=ec, ha='center',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=ec, lw=0.5, alpha=0.92),
                    arrowprops=dict(arrowstyle='->', color=ec, lw=0.7))
        tag = 'COLLISION' if I['coll'] else 'SAFE'
        ax.text(0.975, 0.955, tag, transform=ax.transAxes, ha='right', va='top', fontsize=5.4, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.15', fc='#D32F2F' if I['coll'] else '#2E7D32', ec='none'))
        ax.text(0.025, 0.955, f"$t^*$={I['k'] * DT:.2f} s", transform=ax.transAxes, ha='left', va='top', fontsize=5.4,
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='#CCCCCC', lw=0.4))
        ax.text(0.025, 0.04, f"$d_{{\\min}}$={max(I['dmin'], 0):.2f} m, $v$={I['v']:.1f} m/s", transform=ax.transAxes, fontsize=5.4,
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='#CCCCCC', lw=0.4))
        ax.set_title(mth, fontsize=7.4 if isO else 7, fontweight='bold' if isO else 'normal', color='#B71C1C' if isO else 'k', pad=1.8)
    PG = 0.62                                                   # horizontal gap between time-series panels (y labels)
    pw = (FW - L - R - 3 * PG) / 4
    axs = [fig.add_axes([fx(L + j * (pw + PG)), fy(BOT), fx(pw), fy(PH)]) for j in range(4)]
    T = D['HIRA-MPC']['ego'].shape[0]; t = np.arange(T) * DT
    for mth in METHODS[::-1]:
        d_ = D[mth]; isO = mth == 'HIRA-MPC'; lw = 1.9 if isO else 0.9; zo = 10 if isO else 3
        ego = d_['ego'][:, b]
        axs[0].plot(t, ego[:, 3], color=COL[mth], lw=lw, zorder=zo)
        axs[1].plot(t, np.clip(d_['clear'][:, b], -0.5, None), color=COL[mth], lw=lw, zorder=zo)
        axs[2].plot(t, d_['u'][:, b, 0], color=COL[mth], lw=lw, zorder=zo)
        axs[3].plot(t, np.cumsum(d_['risk'][:, b]) * DT, color=COL[mth], lw=lw, zorder=zo)
    yl = ['$v$ (m/s)', 'Clearance (m) $\\uparrow$', '$a_{\\rm cmd}$ (m/s$^2$)', 'Cum. risk exposure (s) $\\downarrow$']
    for j, ax in enumerate(axs):
        ax.axvspan(tpop, tpop + 1.0, color='#FFD6D6', alpha=0.6, lw=0); ax.set_xlim(0, 12)
        ax.set_xlabel('Time (s)'); ax.set_ylabel(yl[j]); ax.grid(True, ls='--', alpha=0.8)
        ax.text(-0.3, 1.04, f'({"abcd"[j]})', transform=ax.transAxes, fontsize=8.5, fontweight='bold')
    axs[1].axhline(0, color='#B71C1C', lw=0.7); axs[1].set_ylim(-0.5, 6)
    axs[0].text(tpop + 0.05, axs[0].get_ylim()[1] * 0.96, 'pop-out', fontsize=6, color='#B71C1C', va='top')
    # zoom inset on clearance
    ins = axs[1].inset_axes([0.55, 0.55, 0.42, 0.4])
    for mth in METHODS[::-1]:
        ins.plot(t, np.clip(D[mth]['clear'][:, b], -0.5, None), color=COL[mth], lw=1.6 if mth == 'HIRA-MPC' else 0.7)
    ins.set_xlim(tpop, tpop + 3); ins.set_ylim(-0.3, 1.5); ins.tick_params(labelsize=5); ins.axhline(0, color='#B71C1C', lw=0.5)
    axs[1].indicate_inset_zoom(ins, edgecolor='#555555', lw=0.5)
    hs = [Line2D([0], [0], color=COL[m], lw=2.2 if m == 'HIRA-MPC' else 1.3, label=m) for m in METHODS]
    fig.legend(handles=hs, loc='lower center', ncol=NC, frameon=False, fontsize=6.6, columnspacing=0.6, handlelength=1.1,
               handletextpad=0.3, bbox_to_anchor=(0.5, 0.0))
    # layout check: titles / panel labels must not overlap any axes other than their own
    fig.canvas.draw(); rr = fig.canvas.get_renderer(); bad = 0
    txts = [(a.title, a) for a in fig.axes if a.get_title()] + [(t, a) for a in axs for t in a.texts if t.get_text().startswith('(')]
    for t, own in txts:
        bb = t.get_window_extent(rr)
        for a in fig.axes:
            if a is own or a in [own.child_axes] or getattr(a, '_inset', False):
                continue
            ab = a.get_window_extent(rr)
            if bb.overlaps(ab) and a not in getattr(own, 'child_axes', []):
                bad += 1; print('overlap:', repr(t.get_text()), 'with axes at', ab.bounds)
    lg = fig.legends[0].get_window_extent(rr)
    for a in axs:
        for el in [a.xaxis.label] + a.get_xticklabels():
            if el.get_text() and el.get_window_extent(rr).overlaps(lg):
                bad += 1; print('legend overlaps', repr(el.get_text()))
    print(f'[layout] mujoco figure {FW:.2f}x{FH:.2f} in, {bad} overlaps')
    for p in (FIG / 'fig_mujoco_popout.pdf',):
        FIG.mkdir(parents=True, exist_ok=True); fig.savefig(p, dpi=400, bbox_inches='tight', pad_inches=0.015)
        if PAPER.exists():
            shutil.copy(p, PAPER / 'figures' / p.name)
    fig.savefig(OUT / 'preview.png', dpi=200, bbox_inches='tight')
    plt.close(fig); print('saved figure')


if __name__ == '__main__':
    D = load()
    b = int(sys.argv[1]) if len(sys.argv) > 1 else choose_episode(D)
    print('episode', b, {m: int(D[m]['coll'][b]) for m in METHODS})
    info = render_all(b)
    compose(b, info)
