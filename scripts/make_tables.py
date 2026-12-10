"""LaTeX tables (bold = best, underline = second best). Written to results/tables."""
import sys, json
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))  # repository root
from hira.common import RES, MOD, TAB, FAMILIES, FAM_LABEL

PAPER = RES.parent.parent / 'paper' / 'TITS'   # optional: only used if the manuscript folder exists next to the code
METHODS = ['HIRA-MPC', 'GuideFlow', 'BridgeDrive', 'DiffusionDrive', 'Diffusion Planner', 'DIAL-MPC', 'MBD', 'TD-MPC2', 'DRF', 'DCBF-MPC', 'RAMPC', 'Neural-Fly']
REF = {'GuideFlow': 'liu2026guideflow', 'BridgeDrive': 'liu2026bridgedrive', 'DiffusionDrive': 'liao2025diffusiondrive', 'Diffusion Planner': 'zheng2025diffusionplanner', 'DIAL-MPC': 'xue2025dialmpc', 'MBD': 'pan2024mbd', 'TD-MPC2': 'hansen2024tdmpc2', 'DRF': 'kolekar2020drf',
       'DCBF-MPC': 'zeng2021dcbf', 'RAMPC': 'kohler2021rampc', 'Neural-Fly': 'oconnell2022neuralfly'}


def J(n):
    p = MOD / n
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def write(name, s):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text(s, encoding='utf-8')
    if PAPER.exists():
        (PAPER / 'tables' / name).write_text(s, encoding='utf-8'); print('wrote', name)


def rankfmt(vals, fmt, higher=True):
    """returns formatted strings with \\textbf for best and \\underline for second best."""
    v = np.array([float(fmt.format(x)) if not np.isnan(x) else np.nan for x in vals], float)
    key = -v if higher else v
    order = np.argsort(np.where(np.isnan(key), np.inf, key), kind='stable')
    uniq = sorted(set(np.round(key[~np.isnan(key)], 6)))
    out = []
    for x, k in zip(v, key):
        s = fmt.format(x) if not np.isnan(x) else '--'
        if not np.isnan(k) and len(uniq) > 0 and np.round(k, 6) == uniq[0]:
            s = '\\textbf{' + s + '}'
        elif not np.isnan(k) and len(uniq) > 1 and np.round(k, 6) == uniq[1]:
            s = '\\underline{' + s + '}'
        out.append(s)
    return out


def pooled(res, m, key, fams):
    o = []
    for f in fams:
        k = f'{m}|{f}'
        if k in res:
            o += list(res[k][key])
    return np.array(o, float)


SHORT_FAM = {'nominal': 'Nom.', 'lowmu': 'Low-$\\mu$', 'payload': 'Payl.', 'sensor': 'Sens.', 'popout': 'Pop.', 'task': 'Task', 'compound': 'Comp.'}


def table_main():
    res = J('main_results.json')
    if res is None:
        return
    fams = [f for f in FAMILIES if f'HIRA-MPC|{f}' in res]
    shift = [f for f in fams if f != 'nominal']
    cols = [('success', 'SR (\\%)$\\uparrow$', 100, '{:.1f}', True, fams),
            ('success', 'SR$_{\\rm shift}$ (\\%)$\\uparrow$', 100, '{:.1f}', True, shift),
            ('collision', 'CR (\\%)$\\downarrow$', 100, '{:.1f}', False, fams),
            ('offroad', 'RD (\\%)$\\downarrow$', 100, '{:.1f}', False, fams),
            ('risk_exp', 'RE (s)$\\downarrow$', 1, '{:.3f}', False, fams),
            ('min_clear', '$d_{\\min}$ (m)$\\uparrow$', 1, '{:.2f}', True, fams),
            ('avg_speed', '$\\bar v$ (m/s)$\\uparrow$', 1, '{:.2f}', True, fams),
            ('rms_jerk', 'Jerk (m/s$^3$)$\\downarrow$', 1, '{:.2f}', False, fams),
            ('energy', 'E (kWh/100\\,km)$\\downarrow$', 1, '{:.1f}', False, fams),
            ('step_ms', 't$_{\\rm c}$ (ms)$\\downarrow$', 1, '{:.1f}', False, fams)]
    cells = {}
    for key, _, sc, fm, hi, ff in cols:
        vals = [np.mean(pooled(res, m, key, ff)) * sc for m in METHODS]
        if key == 'step_ms':
            # per-step time of every method from the dedicated timing experiment (mean of the batch sizes 32 and
            # 128, which bracket the benchmark batch of 64), so that all methods share one measurement condition
            tm = J('timing_results.json') or {}
            vals = [float(np.mean([tm[f'{m}|{b}']['mean'] for b in (32, 128)])) if f'{m}|32' in tm else v
                    for v, m in zip(vals, METHODS)]
        cells[(key, tuple(ff))] = rankfmt(vals, fm, hi)
    head = ' & '.join(['Method'] + [c[1] for c in cols])
    rows = []
    for i, m in enumerate(METHODS):
        nm = m if m == 'HIRA-MPC' else f'{m}~\\cite{{{REF[m]}}}'
        if m == 'HIRA-MPC':
            nm = '\\textbf{HIRA-MPC (ours)}'
        rows.append(' & '.join([nm] + [cells[(c[0], tuple(c[5]))][i] for c in cols]) + ' \\\\')
        if m == 'HIRA-MPC':
            rows.append('\\midrule')
    n = len(fams) * len(res[f'HIRA-MPC|{fams[0]}']['success'])
    s = ('\\begin{table*}[!t]\n\\centering\n\\caption{Closed-loop results pooled over the @NF@ benchmark families (@NE@ episodes per method). '
         'SR: success rate; SR$_{\\rm shift}$: success rate over the six shifted families; CR: collision rate; RD: road-departure rate; '
         'RE: risk exposure; $d_{\\min}$: minimum clearance; $\\bar v$: average speed; E: traction energy; t$_{\\rm c}$: wall-clock time per '
         'control step for a batch of 64 vehicles on one GPU. Best in bold, second best underlined.}\n\\label{tab:main}\n'
         '\\setlength{\\tabcolsep}{3.2pt}\\renewcommand{\\arraystretch}{1.05}\n\\footnotesize\n'
         '\\begin{tabular}{l' + 'c' * len(cols) + '}\n\\toprule\n' + head + ' \\\\\n\\midrule\n' + '\n'.join(rows) +
         '\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n').replace('@NF@', str(len(fams))).replace('@NE@', str(n))
    write('tab_main.tex', s)
    # per-family success / risk table for the supplementary material
    # methods as rows, families as columns (twelve methods do not fit as columns in one column width)
    cols = {f: rankfmt([np.mean(res[f'{m}|{f}']['success']) * 100 for m in METHODS], '{:.1f}', True) for f in fams}
    rows = []
    for i, m in enumerate(METHODS):
        nm = '\\textbf{HIRA-MPC (ours)}' if m == 'HIRA-MPC' else m
        rows.append(' & '.join([nm] + [cols[f][i] for f in fams]) + ' \\\\')
        if i == 0:
            rows.append('\\midrule')
    s = ('\\begin{table}[H]\n\\centering\n\\caption{Per-family success rate (\\%) of all methods.}\n\\label{tab:perfamily}\n'
         '\\setlength{\\tabcolsep}{2.4pt}\\footnotesize\n\\begin{tabular}{l' + 'c' * len(fams) + '}\n\\toprule\nMethod & ' +
         ' & '.join(SHORT_FAM[f] for f in fams) + ' \\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('tab_perfamily_supp.tex', s)


def table_ablation():
    res = J('ablation_results.json')
    if res is None:
        return
    res = {k: v for k, v in res.items() if not k.startswith('_')}
    names = list(dict.fromkeys(k.split('|')[0] for k in res))
    fams = [f for f in FAMILIES if f'{names[0]}|{f}' in res]
    stress = [s for s in ('stress_mu', 'stress_sensor', 'stress_lag') if all(f'{n}|{s}' in res for n in names)]
    lab = {'nominal': 'Nom.', 'lowmu': 'Low-$\\mu$', 'payload': 'Payl.', 'sensor': 'Sens.', 'popout': 'Pop.', 'task': 'Task',
           'compound': 'Comp.', 'stress_mu': '$\\mu{=}0.32$', 'stress_sensor': 'Sens.$^{\\max}$', 'stress_lag': 'Lag$^{\\max}$'}
    cols = fams + stress
    srs = {f: rankfmt([np.mean(res[f'{n}|{f}']['success']) * 100 for n in names], '{:.1f}', True) for f in cols}
    avg = rankfmt([np.mean([np.mean(res[f'{n}|{f}']['success']) for f in cols]) * 100 for n in names], '{:.1f}', True)
    rex = rankfmt([np.mean([np.mean(res[f'{n}|{f}']['risk_exp']) for f in cols]) for n in names], '{:.3f}', False)
    jk = rankfmt([np.mean([np.mean(res[f'{n}|{f}']['rms_jerk']) for f in cols]) for n in names], '{:.2f}', False)
    rows = []
    for i, n in enumerate(names):
        nm = n.replace('HIRA-MPC (full)', '\\textbf{HIRA-MPC (full)}').replace('w/o test-time calibration', 'w/o cross-modal TTA')
        rows.append(' & '.join([nm] + [srs[f][i] for f in cols] + [avg[i], rex[i], jk[i]]) + ' \\\\')
        if i == 0:
            rows.append('\\midrule')
    grp = ''
    if stress:
        grp = (' & \\multicolumn{%d}{c}{Benchmark families} & \\multicolumn{%d}{c}{Severe shift} & \\multicolumn{3}{c}{Mean over columns} \\\\\n'
               '\\cmidrule(lr){2-%d}\\cmidrule(lr){%d-%d}\\cmidrule(lr){%d-%d}\n') % (
            len(fams), len(stress), len(fams) + 1, len(fams) + 2, len(cols) + 1, len(cols) + 2, len(cols) + 4)
    s = ('\\begin{table*}[!t]\n\\centering\n\\caption{Ablation study: success rate (\\%) on each benchmark family and at the most severe level '
         'of each shift sweep ($\\mu=0.32$, maximum sensor degradation, $3\\times$ actuator lag), together with the column-averaged success rate, '
         'risk exposure (s), and RMS jerk (m/s$^3$). Each variant removes or replaces one mechanism of HIRA-MPC. Best in bold, second best underlined.}\n'
         '\\label{tab:ablation}\n\\setlength{\\tabcolsep}{2.6pt}\\footnotesize\n\\begin{tabular}{l' + 'c' * (len(cols) + 3) + '}\n\\toprule\n' + grp +
         'Variant & ' + ' & '.join(lab[c] for c in cols) + ' & SR$\\uparrow$ & RE$\\downarrow$ & Jerk$\\downarrow$ \\\\\n\\midrule\n' +
         '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
    write('tab_ablation.tex', s)

if __name__ == '__main__':
    table_main(); table_ablation()
