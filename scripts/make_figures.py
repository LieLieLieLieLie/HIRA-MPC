"""Figures for HIRA-MPC (IEEE T-ITS). All figures are regenerated from results/models/*.json|npz.
Style: Times New Roman, no figure titles, PDF only, unified palette/method order, (a)-(h) labels."""
import sys, json, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))  # repository root
from hira.common import RES, FIG, MOD, FAMILIES, FAM_LABEL, DT

PAPER = RES.parent.parent / 'paper' / 'TITS'   # optional: only used if the manuscript folder exists next to the code
METHODS = ['HIRA-MPC', 'GuideFlow', 'BridgeDrive', 'DiffusionDrive', 'Diffusion Planner', 'DIAL-MPC', 'MBD', 'TD-MPC2', 'DRF', 'DCBF-MPC', 'RAMPC', 'Neural-Fly']
PAL = ['#FF6666', '#FFAA53', '#50CC55', '#3399FF', '#6666FF', '#9933FF', '#00C4C4', '#4D4D4D', '#B8860B', '#D65A9A', '#8C6D31', '#2E8B57']
COL = dict(zip(METHODS, PAL))
OURS = '#FF6666'
CM_POS = LinearSegmentedColormap.from_list('pos', ['#FFFFFF', '#FF4F4F'])
CM_SGN = LinearSegmentedColormap.from_list('sgn', ['#007FFF', '#FFFFFF', '#FF4F4F'])
FAM_SHORT = {'nominal': 'Nom.', 'lowmu': 'Low-$\\mu$', 'payload': 'Payload', 'sensor': 'Sensor', 'popout': 'Pop-out',
             'task': 'Task', 'compound': 'Comp.'}

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'grid.color': '#E3E6EA', 'grid.linewidth': 0.5, 'lines.linewidth': 1.2,
})
W1, W2 = 3.5, 7.16      # IEEE single / double column width (in)


def lab(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left')


def grid(ax, axis='y'):
    ax.grid(True, axis=axis, ls='--', alpha=0.8); ax.set_axisbelow(True)


def check_overlap(fig, name, tol=1.0):
    """report pairs of visible text artists whose bounding boxes overlap (layout check without rendering previews)."""
    drawn = []
    orig = matplotlib.text.Text.draw

    def rec(self, renderer):
        drawn.append(self)
        return orig(self, renderer)
    matplotlib.text.Text.draw = rec
    try:
        fig.canvas.draw()
    finally:
        matplotlib.text.Text.draw = orig
    r = fig.canvas.get_renderer()
    items = []
    for t in dict.fromkeys(drawn):
        if not t.get_visible() or not t.get_text().strip():
            continue
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width < 1 or bb.height < 1:
            continue
        rot = t.get_rotation() % 180
        ax = t.axes
        aid = fig.axes.index(ax) if ax in fig.axes else -1
        items.append((f'{t.get_text().strip()[:26]}@{aid}', bb, rot))
    bad = []
    for i in range(len(items)):
        a = items[i][1]
        for j in range(i + 1, len(items)):
            b = items[j][1]
            ra, rb = items[i][2], items[j][2]
            if (ra not in (0, 90) or rb not in (0, 90)):
                continue  # rotated labels: axis-aligned boxes are not meaningful

            ox = min(a.x1, b.x1) - max(a.x0, b.x0); oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > tol and oy > tol:
                bad.append(f'OVL  {items[i][0]!r} x {items[j][0]!r} ({ox:.0f}x{oy:.0f}px)')
    print(f'[layout] {name}: {len(items)} texts, {len(bad)} issues')
    for s in bad[:25]:
        print('   ', s)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / f'{name}.pdf'
    check_overlap(fig, name)
    fig.savefig(p, bbox_inches='tight', pad_inches=0.02)
    if PAPER.exists():
        shutil.copy(p, PAPER / 'figures' / p.name)
    plt.close(fig); print('saved', p)


def J(name):
    p = MOD / name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0, 0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def legend_methods(fig, y=1.0, ncol=6, methods=METHODS, fs=8, extra=(), loc='lower center'):
    hs = [Line2D([0], [0], color=COL[m], lw=2.4 if m == 'HIRA-MPC' else 1.6, label=m) for m in methods]
    for h, l in extra:
        h.set_label(l); hs.append(h)
    fig.legend(handles=hs, loc=loc, ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y),
               columnspacing=0.9, handlelength=1.4, handletextpad=0.35, fontsize=fs)


def pooled(res, m, key, fams=FAMILIES):
    out = []
    for f in fams:
        k = f'{m}|{f}'
        if k in res:
            out += list(res[k][key])
    return np.array(out, float)


# =================================================================== Fig. main benchmark (2x4)
def fig_main():
    res = J('main_results.json')
    if res is None:
        return
    fams = [f for f in FAMILIES if any(f'{m}|{f}' in res for m in METHODS)]
    fig = plt.figure(figsize=(W2, 4.6))
    gs = fig.add_gridspec(2, 4, wspace=0.42, hspace=0.30, left=0.07, right=0.99, top=0.90, bottom=0.17)
    # (a) success heatmap
    ax = fig.add_subplot(gs[0, 0:2])
    S = np.array([[np.mean(res[f'{m}|{f}']['success']) * 100 if f'{m}|{f}' in res else np.nan for f in fams] for m in METHODS])
    im = ax.imshow(S, cmap=CM_POS, vmin=0, vmax=100, aspect='auto')
    for i in range(S.shape[0]):
        for j in range(S.shape[1]):
            best = np.nanmax(S[:, j]) == S[i, j]
            ax.text(j, i, f'{S[i, j]:.0f}', ha='center', va='center', fontsize=7,
                    fontweight='bold' if best else 'normal', color='#111111')
    ax.set_xticks(range(len(fams))); ax.set_xticklabels([FAM_SHORT[f] for f in fams], fontsize=7.5)
    ax.set_yticks(range(len(METHODS))); ax.set_yticklabels(METHODS, fontsize=7)
    ax.get_yticklabels()[0].set_color('#C62828'); ax.get_yticklabels()[0].set_fontweight('bold')
    pos = ax.get_position()
    ax.set_position([pos.x0, pos.y0, pos.width - 0.085, pos.height])
    cax = fig.add_axes([pos.x0 + pos.width - 0.075, pos.y0, 0.009, pos.height])
    cb = fig.colorbar(im, cax=cax); cb.set_label('Success rate (%) $\\uparrow$', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.spines[:].set_visible(False); lab(ax, '(a)', x=-0.27)
    # (b) collision rate with Wilson 95% CI (pooled over families)
    ax = fig.add_subplot(gs[0, 2])
    for i, m in enumerate(METHODS):
        c = pooled(res, m, 'collision', fams)
        p, lo, hi = wilson(c.sum(), len(c))
        ax.bar(i + 1, p * 100, color=COL[m], edgecolor='k' if i == 0 else 'none', lw=0.6, width=0.75)
        ax.errorbar(i + 1, p * 100, yerr=[[p * 100 - lo * 100], [hi * 100 - p * 100]], color='k', capsize=2, lw=0.8)
    ax.set_xticks(range(1, len(METHODS) + 1)); ax.set_xticklabels([]); ax.set_xlim(0.4, len(METHODS) + 0.6)
    ax.set_ylabel('Collision rate (%) $\\downarrow$'); grid(ax); lab(ax, '(b)', x=-0.32)
    # (c) off-road rate
    ax = fig.add_subplot(gs[0, 3])
    for i, m in enumerate(METHODS):
        c = pooled(res, m, 'offroad', fams); p, lo, hi = wilson(c.sum(), len(c))
        ax.bar(i + 1, p * 100, color=COL[m], edgecolor='k' if i == 0 else 'none', lw=0.6, width=0.75)
        ax.errorbar(i + 1, p * 100, yerr=[[p * 100 - lo * 100], [hi * 100 - p * 100]], color='k', capsize=2, lw=0.8)
    ax.set_xticks(range(1, len(METHODS) + 1)); ax.set_xticklabels([]); ax.set_xlim(0.4, len(METHODS) + 0.6)
    ax.set_ylabel('Road-departure rate (%) $\\downarrow$'); grid(ax); lab(ax, '(c)', x=-0.32)
    # (d) Pareto: average speed vs risk exposure (mean +- CI)
    ax = fig.add_subplot(gs[1, 0])
    for m in METHODS:
        s_ = boot_ci(pooled(res, m, 'avg_speed', fams)); r_ = boot_ci(pooled(res, m, 'risk_exp', fams))
        ax.errorbar(s_[0], r_[0], xerr=[[s_[0] - s_[1]], [s_[2] - s_[0]]], yerr=[[r_[0] - r_[1]], [r_[2] - r_[0]]],
                    fmt='*' if m == 'HIRA-MPC' else 'o', ms=10 if m == 'HIRA-MPC' else 5, color=COL[m],
                    mec='k' if m == 'HIRA-MPC' else 'none', mew=0.5, elinewidth=0.7, capsize=1.5, zorder=10 if m == 'HIRA-MPC' else 3)
    ax.set_yscale('log'); ax.set_xlabel('Average speed (m/s) $\\uparrow$'); ax.set_ylabel('Risk exposure (s) $\\downarrow$')
    grid(ax, 'both'); lab(ax, '(d)', x=-0.30)
    # (e) min TTC ECDF (shift families only) with zoom
    ax = fig.add_subplot(gs[1, 1])
    sf = [f for f in fams if f != 'nominal']
    for m in METHODS[::-1]:
        x = np.sort(np.clip(pooled(res, m, 'min_ttc', sf), 0, 10)); y = np.arange(1, len(x) + 1) / max(1, len(x))
        ax.step(x, y, where='post', color=COL[m], lw=2.0 if m == 'HIRA-MPC' else 1.0, zorder=10 if m == 'HIRA-MPC' else 3)
    ax.axvline(1.0, color='#333333', ls=':', lw=0.8); ax.text(1.08, 0.04, 'TTC$=$1 s', fontsize=7)
    ax.set_xlabel('Minimum TTC (s) $\\uparrow$'); ax.set_ylabel('Empirical CDF $\\downarrow$'); ax.set_xlim(0, 10); grid(ax, 'both')
    lab(ax, '(e)', x=-0.30)
    # (f) risk exposure box plot (log)
    ax = fig.add_subplot(gs[1, 2])
    data = [np.clip(pooled(res, m, 'risk_exp', fams), 1e-3, None) for m in METHODS]
    bp = ax.boxplot(data, patch_artist=True, widths=0.65, showfliers=False, medianprops=dict(color='k', lw=0.8),
                    whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    for p_, m in zip(bp['boxes'], METHODS):
        p_.set_facecolor(COL[m]); p_.set_alpha(0.9); p_.set_linewidth(0.6)
    ax.set_yscale('log'); ax.set_xticks(range(1, len(METHODS) + 1)); ax.set_xticklabels(METHODS, rotation=55, ha='right', fontsize=6.5)
    ax.set_xlim(0.4, len(METHODS) + 0.6)
    ax.set_ylabel('Risk exposure (s) $\\downarrow$'); grid(ax); lab(ax, '(f)', x=-0.32)
    # (g) RMS jerk violin
    ax = fig.add_subplot(gs[1, 3])
    data = [pooled(res, m, 'rms_jerk', fams) for m in METHODS]
    vp = ax.violinplot(data, showmedians=True, widths=0.8)
    for b, m in zip(vp['bodies'], METHODS):
        b.set_facecolor(COL[m]); b.set_alpha(0.85); b.set_edgecolor('none')
    for k in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
        vp[k].set_color('k'); vp[k].set_linewidth(0.6)
    ax.set_xticks(range(1, len(METHODS) + 1)); ax.set_xticklabels(METHODS, rotation=55, ha='right', fontsize=6.5)
    ax.set_xlim(0.4, len(METHODS) + 0.6)
    ax.set_ylabel('RMS jerk (m/s$^3$) $\\downarrow$'); grid(ax); lab(ax, '(g)', x=-0.32)
    legend_methods(fig, y=0.925, fs=7.2)
    save(fig, 'fig_main_benchmark')


# =================================================================== Fig. shift-severity sweeps (1x3)
def fig_sweep():
    res = J('sweep_results.json')
    if res is None:
        return
    kinds = [('mu', 'Friction $\\mu$ (-)', True), ('sensor', 'Sensor level (-)', False),
             ('lag', 'Lag multiplier (-)', False)]
    fig, axs = plt.subplots(1, 3, figsize=(W1, 2.25), sharey=True)
    plt.subplots_adjust(wspace=0.10, left=0.135, right=0.985, top=0.636, bottom=0.19)
    for ai, (kind, xl, inv) in enumerate(kinds):
        ax = axs[ai]
        lv = sorted({float(k.split('|')[1]) for k in res if k.startswith(kind + '|')})
        for m in METHODS[::-1]:
            ys, lo, hi = [], [], []
            for l in lv:
                k = f'{kind}|{l}|{m}'
                if k not in res:
                    ys.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
                s = np.array(res[k]['success']); p, a, b = wilson(s.sum(), len(s))
                ys.append(p * 100); lo.append(a * 100); hi.append(b * 100)
            isO = m == 'HIRA-MPC'
            ax.plot(lv, ys, marker='o' if isO else '.', ms=4.5 if isO else 3, color=COL[m], lw=2.0 if isO else 1.0, zorder=10 if isO else 3)
            if isO:
                ax.fill_between(lv, lo, hi, color=COL[m], alpha=0.18, lw=0)
        if inv:
            ax.invert_xaxis()
        ax.set_xlabel(xl); ax.set_ylim(-3, 103); grid(ax, 'both')
        if ai == 0:
            ax.set_ylabel('Success rate (%) $\\uparrow$')
        else:
            ax.tick_params(labelleft=False)
        lab(ax, f'({"abc"[ai]})', x=-0.42 if ai == 0 else -0.10, y=1.03)
    legend_methods(fig, y=0.705, ncol=4, fs=6.6)
    save(fig, 'fig_shift_sweep')


# =================================================================== Fig. adaptation dynamics (2x2 single col)
def fig_adapt():
    res = J('adapt_results.json')
    if res is None:
        return
    fig, axs = plt.subplots(2, 2, figsize=(W1, 2.9))
    plt.subplots_adjust(wspace=0.45, hspace=0.72, left=0.14, right=0.98, top=0.87, bottom=0.135)
    t = np.arange(len(res['HIRA-MPC|lowmu']['mu'])) * DT
    # (a) friction estimate (lowmu): estimate vs truth (normalised error band)
    ax = axs[0, 0]
    mu = np.array(res['HIRA-MPC|lowmu']['mu']); mt = np.array(res['HIRA-MPC|lowmu']['mu_true'])
    e = mu - mt[None]
    ax.fill_between(t, np.percentile(e, 10, 1), np.percentile(e, 90, 1), color=OURS, alpha=0.25, lw=0, label='HIRA-MPC P10-P90')
    ax.plot(t, np.median(e, 1), color=OURS, lw=1.6, label='HIRA-MPC median')
    if res.get('RAMPC|lowmu', {}).get('mu'):
        mr = np.array(res['RAMPC|lowmu']['mu']); tr = np.arange(len(mr)) * DT
        ax.plot(tr, np.median(mr - mt[None], 1), color=COL['RAMPC'], lw=1.1, ls='--', label='RAMPC median')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('$\\hat{\\mu}-\\mu$ (-)'); grid(ax, 'both'); lab(ax, '(a)', x=-0.36)
    ax.legend(fontsize=6, frameon=False, loc='upper right')
    # (b) input-gain estimate (payload)
    ax = axs[0, 1]
    g = np.array(res['HIRA-MPC|payload']['g']); gt = np.array(res['HIRA-MPC|payload']['g_true'])
    rel = (g - gt[None]) / gt[None] * 100
    ax.fill_between(t, np.percentile(rel, 10, 1), np.percentile(rel, 90, 1), color=OURS, alpha=0.25, lw=0)
    ax.plot(t, np.median(rel, 1), color=OURS, lw=1.6)
    ax.axhline(0, color='k', lw=0.6); ax.set_xlabel('Time (s)'); ax.set_ylabel('Gain error $\\hat{g}$ (%)'); grid(ax, 'both')
    lab(ax, '(b)', x=-0.36)
    # (c) field MAE under sensor degradation, with / without TTA
    ax = axs[1, 0]
    for name, col, ls in (('HIRA-MPC', OURS, '-'), ('w/o TTA', '#3399FF', '--')):
        k = f'{name}|sensor'
        if k in res and res[k]['field']:
            F = np.array(res[k]['field'])   # T,B,4 (mae, iou, vmae, t)
            tt = F[:, 0, 3]; ax.plot(tt, F[:, :, 1].mean(1), color=col, ls=ls, lw=1.5, label=name)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Field IoU (-) $\\uparrow$'); grid(ax, 'both'); lab(ax, '(c)', x=-0.36)
    ax.legend(fontsize=6.5, frameon=False, loc='lower right')
    # (d) minimum clearance with / without adaptation (lowmu + payload)
    ax = axs[1, 1]
    names = ['HIRA-MPC', 'w/o adaptation', 'RAMPC', 'Neural-Fly']; cols = [OURS, '#9E9E9E', COL['RAMPC'], COL['Neural-Fly']]
    data = []
    for n in names:
        d = []
        for f in ('lowmu', 'payload'):
            k = f'{n}|{f}'
            if k in res:
                d += list(res[k]['metrics']['min_clear'])
        data.append(np.array(d))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False, medianprops=dict(color='k', lw=0.8))
    for p_, c in zip(bp['boxes'], cols):
        p_.set_facecolor(c); p_.set_linewidth(0.6)
    ax.axhline(0, color='#B71C1C', lw=0.7, ls='--')
    ax.set_xticks(range(1, 5)); ax.set_xticklabels(['HIRA', 'w/o adapt.', 'RAMPC', 'N.-Fly'], rotation=30, fontsize=7)
    ax.set_ylabel('Clearance (m) $\\uparrow$'); grid(ax); lab(ax, '(d)', x=-0.36, y=1.07)
    save(fig, 'fig_adaptation')


# =================================================================== Fig. fault isolation (2x2 single col)
def fig_faults():
    res = J('fault_results.json')
    if res is None:
        return
    names = {1: 'Camera freeze', 2: 'Prediction fault', 3: 'Actuator fault'}
    fig, axs = plt.subplots(2, 2, figsize=(W1, 2.85))
    plt.subplots_adjust(wspace=0.5, hspace=0.72, left=0.14, right=0.97, top=0.845, bottom=0.135)
    rcol = {'r1': '#FF6666', 'r2': '#3399FF', 'r3': '#50CC55'}
    M = np.zeros((3, 4))
    base = {}
    for r in ('r1', 'r2', 'r3'):
        a = np.array(res['HIRA|0'][r]); base[r] = (np.median(a[40:]), np.percentile(a[40:], 99) - np.median(a[40:]) + 1e-6)
    a = np.array(res['TDMPC2|0']['latent']); base['lat'] = (np.median(a[20:]), np.percentile(a[20:], 99) - np.median(a[20:]) + 1e-6)
    for fi, f in enumerate((1, 2, 3)):
        d = res[f'HIRA|{f}']
        if fi < 3:
            ax = axs.flat[fi]
            for r in ('r1', 'r2', 'r3'):
                a = np.array(d[r]); z = (a - base[r][0]) / base[r][1]
                tt = np.arange(len(a)) * DT
                ax.plot(tt, np.median(z, 1), color=rcol[r], lw=1.3, label=f'$r_{r[1]}$')
            ax.axvline(6.0, color='k', ls=':', lw=0.8); ax.axhline(1.0, color='#555555', ls='--', lw=0.6)
            ax.set_xlabel('Time (s)'); ax.set_ylabel('Residual (-)'); grid(ax, 'both')
            ax.text(0.03, 0.92, names[f], transform=ax.transAxes, fontsize=7.5, va='top',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#BBBBBB', lw=0.4))
            lab(ax, f'({"abc"[fi]})', x=-0.36)
            if fi == 0:
                ax.legend(fontsize=6.5, frameon=False, loc='center right')
        for ri, r in enumerate(('r1', 'r2', 'r3')):
            a = np.array(d[r]); z = (a[int(6.5 / DT):] - base[r][0]) / base[r][1]
            M[fi, ri] = np.clip(np.median(z), 0, None)
        a = np.array(res[f'TDMPC2|{f}']['latent']); z = (a[int(6.5 / (2 * DT)):] - base['lat'][0]) / base['lat'][1]
        M[fi, 3] = np.clip(np.median(z), 0, None)
    ax = axs[1, 1]
    Mn = M / (M.max(1, keepdims=True) + 1e-9)
    im = ax.imshow(Mn, cmap=CM_POS, vmin=0, vmax=1, aspect='auto')
    for i in range(3):
        for j in range(4):
            ax.text(j, i, f'{Mn[i, j]:.2f}', ha='center', va='center', fontsize=7)
    ax.set_xticks(range(4)); ax.set_xticklabels(['$r_1$', '$r_2$', '$r_3$', 'TD-MPC2\nlatent'], fontsize=7)
    ax.set_yticks(range(3)); ax.set_yticklabels(['Cam.', 'Pred.', 'Act.'], fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.ax.tick_params(labelsize=6); cb.set_label('Row-norm. response', fontsize=7)
    lab(ax, '(d)', x=-0.36)
    save(fig, 'fig_fault_isolation')
    save_json_local(dict(M=M.tolist()), 'fault_matrix.json')


def save_json_local(o, name):
    (MOD / name).write_text(json.dumps(o, indent=1), encoding='utf-8')


# =================================================================== Fig. transport error vs horizon (1x3 double col)
def fig_transport():
    res = J('transport_results.json')
    if res is None:
        return
    h = np.array(res['horizon_s'])
    fig, axs = plt.subplots(1, 3, figsize=(W1, 2.0), sharey=True)
    plt.subplots_adjust(wspace=0.10, left=0.135, right=0.985, top=0.71, bottom=0.21)
    sty = {'static': ('#9E9E9E', 'Static field'), 'splat': ('#3399FF', 'Physics transport'), 'full': (OURS, 'Physics + residual (ours)')}
    for ai, fam in enumerate(('nominal', 'popout', 'sensor')):
        ax = axs[ai]
        if fam not in res:
            continue
        for mode, (c, nm) in sty.items():
            for src, ls in (('learned', '-'), ('gt', ':')):
                E = np.array(res[fam][f'{src}|{mode}']['err'])
                m = E.mean(0); se = E.std(0) / np.sqrt(len(E))
                ax.plot(h, m, color=c, ls=ls, lw=1.8 if mode == 'full' else 1.1, marker='o' if (mode == 'full' and src == 'learned') else None, ms=3)
                if src == 'learned':
                    ax.fill_between(h, m - 1.96 * se, m + 1.96 * se, color=c, alpha=0.15, lw=0)
        # Lemma 2 envelope fitted at h=0.25s: eps_R + c1*h + c2*h^2 (from learned-field 'full' errors)
        E = np.array(res[fam]['learned|full']['err']).mean(0)
        A = np.stack([np.ones_like(h), h, h ** 2], 1); co = np.linalg.lstsq(A, E, rcond=None)[0]; co = np.maximum(co, 0)
        env_ = A @ co * 1.15
        ax.plot(h, env_, color='k', lw=0.8, ls='-.')
        if ai == 0:
            ax.text(h[-1], env_[-1], 'Lemma 2\nenvelope', fontsize=6, ha='right', va='bottom')
        ax.set_xlabel('Horizon (s)'); grid(ax, 'both')
        if ai == 0:
            ax.set_ylabel('Field MAE (-) $\\downarrow$')
        else:
            ax.tick_params(labelleft=False)
        ax.text(0.05, 0.95, FAM_LABEL[fam], transform=ax.transAxes, fontsize=6.5, va='top',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='#BBBBBB', lw=0.4))
        lab(ax, f'({"abc"[ai]})', x=-0.42 if ai == 0 else -0.10, y=1.03)
    hs = [Line2D([0], [0], color=c, lw=1.6, label=nm) for c, nm in sty.values()]
    hs += [Line2D([0], [0], color='k', lw=1.2, ls='-', label='learned $\\hat{R}$ input'),
           Line2D([0], [0], color='k', lw=1.2, ls=':', label='ground-truth $R$ input')]
    fig.legend(handles=hs, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.775), fontsize=6.6,
               columnspacing=1.0, handlelength=1.8)
    save(fig, 'fig_transport_horizon')


# =================================================================== Fig. sensitivity (1x2 single col)
def fig_sens():
    res = J('sens2_results.json')
    if res is None:
        return
    th = sorted({float(k.split('|')[0]) for k in res}); lm = sorted({float(k.split('|')[1]) for k in res})
    S = np.full((len(th), len(lm)), np.nan); R = S.copy()
    for k, v in res.items():
        a, b = (float(x) for x in k.split('|'))
        i, j = th.index(a), lm.index(b)
        S[i, j] = np.mean(v['success']) * 100; R[i, j] = np.mean(v['risk_exp'])
    fig, axs = plt.subplots(1, 2, figsize=(W1, 1.85))
    plt.subplots_adjust(wspace=0.75, left=0.13, right=0.92, top=0.95, bottom=0.22)
    for ai, (M, cl) in enumerate(((S, 'Success (%) $\\uparrow$'), (R, 'Risk exposure (-) $\\downarrow$'))):
        ax = axs[ai]
        im = ax.imshow(M, cmap=CM_POS, aspect='auto', origin='lower', vmin=np.nanmin(M) - 1e-6, vmax=np.nanmax(M))
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f'{M[i, j]:.1f}' if ai == 0 else f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6.5 if ai == 0 else 5.5)
        ax.set_xticks(range(len(lm))); ax.set_xticklabels([f'{b:g}' for b in lm], fontsize=6.5)
        ax.set_yticks(range(len(th))); ax.set_yticklabels([f'{a:g}' for a in th], fontsize=7)
        ax.set_xlabel('Bound width $\\beta$ (-)'); ax.set_ylabel('Corridor level $\\theta_c$ (-)' if ai == 0 else '')
        i0 = th.index(0.4) if 0.4 in th else None; j0 = lm.index(2.0) if 2.0 in lm else None
        if i0 is not None and j0 is not None:
            ax.add_patch(plt.Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, fill=False, ec='k', lw=1.2))
        cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.04); cb.ax.tick_params(labelsize=6); cb.set_label(cl, fontsize=7)
        lab(ax, f'({"ab"[ai]})', x=-0.42)
    save(fig, 'fig_sensitivity')


# =================================================================== Fig. computation (1x2 single col)
def fig_timing():
    res = J('timing_results.json')
    if res is None:
        return
    Bs = [1, 8, 32, 128]
    fig, axs = plt.subplots(1, 2, figsize=(W1, 2.0))
    plt.subplots_adjust(wspace=0.5, left=0.13, right=0.98, top=0.70, bottom=0.2)
    ax = axs[0]
    for m in METHODS[::-1]:
        y = [res.get(f'{m}|{b}', {}).get('mean', np.nan) / b for b in Bs]
        isO = m == 'HIRA-MPC'
        ax.plot(Bs, y, marker='o' if isO else '.', color=COL[m], lw=2.0 if isO else 1.0, ms=4, zorder=10 if isO else 3)
    y = [res.get(f'HIRA-single-rate|{b}', {}).get('mean', np.nan) / b for b in Bs]
    ax.plot(Bs, y, marker='s', color=OURS, ls='--', lw=1.2, ms=3)
    ax.axhline(50, color='k', lw=0.7, ls=':'); ax.text(1.1, 55, '20 Hz budget', fontsize=6.5)
    ax.set_xscale('log', base=2); ax.set_yscale('log')
    ax.set_xlabel('Parallel episodes $N_b$ (-)'); ax.set_ylabel('ms / vehicle-step $\\downarrow$'); grid(ax, 'both')
    lab(ax, '(a)', x=-0.36, y=1.06)
    ax = axs[1]
    L = res.get('layers|1', {})
    keys = [k for k in ('AD', 'L1', 'TTA', 'L2', 'L3', 'L4') if k in L and len(L[k]) > 0]
    # amortised per-step cost = mean per call * call frequency / 20 Hz
    freq = {'AD': 1, 'L1': 0.5, 'TTA': 1 / 20, 'L2': 0.25, 'L3': 1, 'L4': 1}
    cl = {'AD': '#B8860B', 'L1': '#FF6666', 'TTA': '#FFAA53', 'L2': '#3399FF', 'L3': '#50CC55', 'L4': '#9933FF'}
    bot_m = 0; bot_s = 0
    for k in keys:
        v = np.mean(L[k]); am = v * freq[k]
        ax.bar(0, am, bottom=bot_m, color=cl[k], width=0.55, label=k); bot_m += am
        ax.bar(1, v, bottom=bot_s, color=cl[k], width=0.55); bot_s += v
        if v > 2.5:
            ax.text(1.32, bot_s - v / 2, f'{v:.1f}', fontsize=6, va='center')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Multi-rate\n(amortized)', 'Single-rate'], fontsize=7)
    ax.set_ylabel('Per-step time (ms) $\\downarrow$'); grid(ax); ax.set_xlim(-0.5, 1.8)
    ax.legend(fontsize=5.8, frameon=False, ncol=1, loc='upper left', handlelength=0.9, labelspacing=0.25)
    lab(ax, '(b)', x=-0.36, y=1.06)
    legend_methods(fig, y=0.995, ncol=4, fs=6.0, loc='upper center', extra=[(Line2D([0], [0], color=OURS, ls='--', marker='s', ms=3), 'HIRA single-rate')])
    save(fig, 'fig_computation')


if __name__ == '__main__':
    which = sys.argv[1:] or ['main', 'sweep', 'adapt', 'faults', 'transport', 'sens', 'timing']
    for w in which:
        try:
            globals()[f'fig_{w}']()
        except Exception as ex:
            import traceback; traceback.print_exc(); print('FAILED', w, ex)
