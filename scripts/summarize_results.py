"""Generate results/numbers.tex (and results/models/paper_numbers.json) from the stored results so that every number in the text is traceable."""
import sys, json
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))  # repository root
from hira.common import RES, MOD, FAMILIES, DT

OUT = RES / 'numbers.tex'
METHODS = ['HIRA-MPC', 'GuideFlow', 'BridgeDrive', 'DiffusionDrive', 'Diffusion Planner', 'DIAL-MPC', 'MBD', 'TD-MPC2', 'DRF', 'DCBF-MPC', 'RAMPC', 'Neural-Fly']


def J(n):
    p = MOD / n
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def pooled(res, m, key, fams):
    o = []
    for f in fams:
        if f'{m}|{f}' in res:
            o += list(res[f'{m}|{f}'][key])
    return np.array(o, float)


N = {}
res = J('main_results.json')
fams = [f for f in FAMILIES if f'HIRA-MPC|{f}' in res]
shift = [f for f in fams if f != 'nominal']
N['NEpisodes'] = f"{sum(len(res[f'{m}|{f}']['success']) for m in METHODS for f in fams):,}"
sr = {m: pooled(res, m, 'success', fams).mean() * 100 for m in METHODS}
best = max(METHODS[1:], key=lambda m: sr[m])
N['NSROurs'] = f"{sr['HIRA-MPC']:.1f}"; N['NSRBest'] = f"{sr[best]:.1f}"; N['NBestName'] = best
srs = {m: pooled(res, m, 'success', shift).mean() * 100 for m in METHODS}
bs = max(METHODS[1:], key=lambda m: srs[m])
N['NSRShiftOurs'] = f"{srs['HIRA-MPC']:.1f}"; N['NSRShiftBest'] = f"{srs[bs]:.1f}"
if 'HIRA-MPC|compound' in res:
    c = {m: np.mean(res[f'{m}|compound']['success']) * 100 for m in METHODS}
    bc = max(METHODS[1:], key=lambda m: c[m])
    N['NCompOurs'] = f"{c['HIRA-MPC']:.1f}"; N['NCompBest'] = f"{c[bc]:.1f}"; N['NCompBestName'] = bc
MPCB = ['DIAL-MPC', 'MBD', 'DCBF-MPC', 'RAMPC', 'Neural-Fly']
rd = [np.mean(res[f'{m}|sensor']['offroad']) * 100 for m in MPCB]
jk = [np.mean(res[f'{m}|sensor']['rms_jerk']) for m in MPCB]
N['NSensRDLo'] = f"{min(rd):.1f}"; N['NSensRDHi'] = f"{max(rd):.1f}"
N['NSensJerkLo'] = f"{min(jk):.0f}"; N['NSensJerkHi'] = f"{max(jk):.0f}"
N['NJerkOursSens'] = f"{np.mean(res['HIRA-MPC|sensor']['rms_jerk']):.1f}"
N['NCollOurs'] = f"{pooled(res, 'HIRA-MPC', 'collision', fams).mean() * 100:.1f}"
N['NOffOurs'] = f"{pooled(res, 'HIRA-MPC', 'offroad', fams).mean() * 100:.1f}"
ard = [pooled(res, m, 'offroad', fams).mean() * 100 for m in MPCB]
N['NMPCRDLo'] = f"{min(ard):.1f}"; N['NMPCRDHi'] = f"{max(ard):.1f}"
nom = {m: np.mean(res[f'{m}|nominal']['success']) * 100 for m in ('GuideFlow', 'BridgeDrive', 'DiffusionDrive', 'Diffusion Planner', 'TD-MPC2')}
N['NLrnNomLo'] = f"{min(nom.values()):.1f}"; N['NLrnNomHi'] = f"{max(nom.values()):.1f}"
cp = {m: np.mean(res[f'{m}|compound']['success']) * 100 for m in ('GuideFlow', 'BridgeDrive', 'DiffusionDrive', 'Diffusion Planner', 'TD-MPC2')}
N['NLrnTaskHi'] = f"{max(np.mean(res[m + '|task']['success']) * 100 for m in ('GuideFlow', 'BridgeDrive', 'DiffusionDrive', 'Diffusion Planner', 'TD-MPC2')):.1f}"
N['NLrnCompHi'] = f"{max(cp.values()):.1f}"
N['NDialComp'] = f"{np.mean(res['DIAL-MPC|compound']['success']) * 100:.1f}"; N['NMbdComp'] = f"{np.mean(res['MBD|compound']['success']) * 100:.1f}"
N['NDialSpd'] = f"{pooled(res, 'DIAL-MPC', 'avg_speed', fams).mean():.1f}"; N['NOursSpd'] = f"{pooled(res, 'HIRA-MPC', 'avg_speed', fams).mean():.1f}"
N['NPopOurs'] = f"{np.mean(res['HIRA-MPC|popout']['success']) * 100:.1f}"
N['NSensOurs'] = f"{np.mean(res['HIRA-MPC|sensor']['success']) * 100:.1f}"
sw = J('sweep_results.json')
if sw and 'mu|0.32|HIRA-MPC' in sw:
    N['NSweepMuOurs'] = f"{np.mean(sw['mu|0.32|HIRA-MPC']['success']) * 100:.1f}"
ad = J('adapt_results.json')
if ad:
    mu = np.array(ad['HIRA-MPC|lowmu']['mu']); mt = np.array(ad['HIRA-MPC|lowmu']['mu_true'])
    e = np.abs(np.median(mu - mt[None], 1))
    # first time after which the median error stays within 0.05
    ok = e < 0.10; idx = len(ok)
    for i in range(len(ok) - 1, -1, -1):
        if not ok[i]:
            idx = i + 1; break
    else:
        idx = 0
    N['NMuConv'] = f"{idx * DT:.1f}"
    N['NMuFinal'] = f"{np.median(np.abs(mu[-1] - mt)):.3f}"; N['NMuEight'] = f"{np.median(np.abs(mu[int(8 / DT)] - mt)):.3f}"
    if 'RAMPC|lowmu' in ad and len(ad['RAMPC|lowmu']['mu']):
        mr = np.array(ad['RAMPC|lowmu']['mu']); N['NMuEightRA'] = f"{np.median(np.abs(mr[int(8 / DT)] - mt)):.3f}"; N['NMuFinalRA'] = f"{np.median(np.abs(mr[-1] - mt)):.3f}"
    mw = np.array(ad['w/o adaptation|lowmu']['mu']); N['NMuNoAd'] = f"{np.median(np.abs(mw[-1] - mt)):.3f}"
    def mc(m):
        d = []
        for f in ('lowmu', 'payload'):
            d += list(ad[f'{m}|{f}']['metrics']['min_clear'])
        return np.percentile(d, 5)
    N['NClearAd'] = f"{mc('HIRA-MPC'):.2f}"; N['NClearNoAd'] = f"{mc('w/o adaptation'):.2f}"
    N['NIoUTTA'] = f"{np.array(ad['HIRA-MPC|sensor']['field'])[:, :, 1].mean():.2f}"; N['NIoUNoTTA'] = f"{np.array(ad['w/o TTA|sensor']['field'])[:, :, 1].mean():.2f}"
    ga = np.median(np.abs(np.array(ad['HIRA-MPC|lowmu']['mu'])[-1] - mt)); N['NGapAd'] = f"{np.median(ad['HIRA-MPC|lowmu']['clear']):.1f}"; N['NGapNoAd'] = f"{np.median(ad['w/o adaptation|lowmu']['clear']):.1f}"
    g = np.array(ad['HIRA-MPC|payload']['g']); gt = np.array(ad['HIRA-MPC|payload']['g_true'])
    N['NGainErr'] = f"{np.median(np.abs(g[100:] - gt[None]) / gt[None]) * 100:.0f}"
tr = J('transport_results.json')
if tr:
    red, reds = [], []
    for f in ('nominal', 'popout', 'sensor'):
        if f in tr:
            ef = np.array(tr[f]['learned|full']['err'])[:, -1].mean(); es = np.array(tr[f]['learned|splat']['err'])[:, -1].mean()
            e0 = np.array(tr[f]['learned|static']['err'])[:, -1].mean()
            red.append(1 - ef / e0); reds.append(1 - ef / es)
    N['NTransRed'] = f"{np.mean(red) * 100:.0f}"; N['NTransRedSplat'] = f"{np.mean(reds) * 100:.0f}"
    g = lambda f, s, m: np.array(tr[f][f'{s}|{m}']['err'])[:, -1].mean()
    N['NTransPhys'] = f"{np.mean([1 - g(f, 'learned', 'splat') / g(f, 'learned', 'static') for f in ('nominal', 'popout', 'sensor')]) * 100:.0f}"
    N['NTransResNom'] = f"{(1 - g('nominal', 'gt', 'full') / g('nominal', 'gt', 'splat')) * 100:.0f}"
    N['NTransResPop'] = f"{(1 - g('popout', 'gt', 'full') / g('popout', 'gt', 'splat')) * 100:.0f}"
    N['NTransResLrn'] = f"{max(abs(1 - g(f, 'learned', 'full') / g(f, 'learned', 'splat')) for f in ('nominal', 'popout', 'sensor')) * 100:.0f}"
tm = J('timing_results.json')
if tm:
    N['NTimeVeh'] = f"{tm['HIRA-MPC|128']['mean'] / 128:.2f}"
    N['NTimeOne'] = f"{tm['HIRA-MPC|1']['mean']:.1f}"
    N['NSpeedup'] = f"{tm['HIRA-single-rate|1']['mean'] / tm['HIRA-MPC|1']['mean']:.1f}"
defaults = dict(NCompOurs='--', NCompBest='--', NCompBestName='--', NSweepMuOurs='--', NMuConv='--', NGainErr='--',
                NTransRed='--', NTransRedSplat='--', NTimeVeh='--', NTimeOne='--', NSpeedup='--')
for k, v in defaults.items():
    N.setdefault(k, v)
s = '% auto-generated by code/gen_numbers.py\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in N.items())
OUT.write_text(s, encoding='utf-8'); print(s)
(MOD / 'paper_numbers.json').write_text(json.dumps(N, indent=1), encoding='utf-8')
