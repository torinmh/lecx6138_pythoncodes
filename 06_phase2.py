"""Phase 2 - profiles, gradient, noise, 1 km ranking (pre-registered rules Q1-Q10).
Usage: python 06_phase2.py <periods comma-separated, e.g. P1  or P1,P2> [gap_km]
P2-dependent replication is only computed when P2 is requested.
"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr

PERIODS = (sys.argv[1] if len(sys.argv) > 1 else 'P1').split(',')
GAP_KM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.045   # 0.045 = pre-registered; 0.100 = post hoc sensitivity
TAG = '' if GAP_KM == 0.045 else f'_gap{int(round(GAP_KM*1000))}'
WINDOWS = {100: 5, 200: 11, 400: 21}
PRIMARY_W = 200
rng = np.random.default_rng(20261201)

s = {1: pd.read_csv('pts_s1.csv'), 2: pd.read_csv('pts_s2.csv')}
cov = pd.read_csv('phase1_coverage_km.csv')
GRID = np.round(np.arange(0, 106.0 + 1e-9, 0.02), 2)

def profile(d, per, nwin):
    v = d[d[f'valid_{per}']].sort_values('km')
    km, z = v.km.values, v[f'dv_{per}'].values
    run = np.concatenate([[0], np.cumsum(np.diff(km) > GAP_KM)])
    sm = np.full(GRID.size, np.nan); g = np.full(GRID.size, np.nan); raw = np.full(GRID.size, np.nan)
    for r in np.unique(run):
        m = run == r
        if m.sum() < 2: continue
        k0, k1 = km[m][0], km[m][-1]
        gi = np.where((GRID >= k0 - 1e-9) & (GRID <= k1 + 1e-9))[0]
        if gi.size < nwin + 2: continue
        zi = np.interp(GRID[gi], km[m], z[m])
        raw[gi] = zi
        h = nwin // 2
        smr = np.full(gi.size, np.nan)
        cs = np.convolve(zi, np.ones(nwin) / nwin, mode='valid')
        smr[h:h + cs.size] = cs
        sm[gi] = smr
        gr = np.full(gi.size, np.nan)
        gr[1:-1] = (smr[2:] - smr[:-2]) / 40.0 * 100.0      # mm per 100 m
        g[gi] = gr
    return raw, sm, g

def seg_metrics(g):
    out = []
    seg = np.floor(GRID - 1e-9).astype(int); seg[0] = 0
    for k in range(106):
        a = np.abs(g[(seg == k) & np.isfinite(g)])
        if a.size >= 25:
            out.append(dict(seg=k, n=a.size, rmax=np.percentile(a, 95), mean=a.mean()))
        else:
            out.append(dict(seg=k, n=a.size, rmax=np.nan, mean=np.nan))
    return pd.DataFrame(out)

def jacc(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else np.nan

def topdec(df, col):
    d = df.dropna(subset=[col]); n = int(np.ceil(0.1 * len(d)))
    return list(d.sort_values(col, ascending=False).seg.values[:n])

def circ_perm(a, b, nperm=1000, minshift=5):
    """one-sided circular-shift test on Spearman rho of aligned 106-length series (NaN-aware)"""
    m = np.isfinite(a) & np.isfinite(b)
    obs = spearmanr(a[m], b[m]).statistic
    shifts = rng.integers(minshift, a.size - minshift + 1, nperm)
    null = []
    for sh in shifts:
        bs = np.roll(b, sh); mm = np.isfinite(a) & np.isfinite(bs)
        null.append(spearmanr(a[mm], bs[mm]).statistic)
    null = np.array(null)
    return float(obs), float((1 + (null >= obs).sum()) / (nperm + 1)), int(m.sum())

res = {}; prof = {}; segs = {}
for per in PERIODS:
    for w, nw in WINDOWS.items():
        for st in (1, 2):
            prof[(per, w, st)] = profile(s[st], per, nw)
        g1, g2 = prof[(per, w, 1)][2], prof[(per, w, 2)][2]
        m = np.isfinite(g1) & np.isfinite(g2)
        dg = g1[m] - g2[m]
        sig = 1.4826 * np.median(np.abs(dg - np.median(dg))) / np.sqrt(2)
        res[f'noise_{per}_{w}'] = dict(sigma_n=float(sig), T=float(3 * sig), n_common=int(m.sum()))
        for st in (1, 2):
            sm = seg_metrics(prof[(per, w, st)][2])
            c = cov[cov.string == st].set_index('seg')
            sm['pct_valid'] = sm.seg.map(c[f'pct_{per}']); sm['conf'] = sm.seg.map(c[f'conf_{per}'])
            sm['gt_T'] = sm.rmax > 3 * sig
            segs[(per, w, st)] = sm

def priority(per, w, st=1):
    sm = segs[(per, w, st)]; T = res[f'noise_{per}_{w}']['T']
    td = topdec(sm, 'rmax')
    pr = sm[sm.seg.isin(td) & (sm.rmax > T) & (sm.conf != 'low')]
    return td, list(pr.seg.values)

for per in PERIODS:
    for w in WINDOWS:
        td, pr = priority(per, w)
        res[f'priority_{per}_{w}'] = dict(topdecile=[int(x) for x in td], priority=[int(x) for x in pr])
        for st in (1, 2):
            sm = segs[(per, w, st)]; d = sm.dropna(subset=['rmax'])
            rho = spearmanr(d.rmax, d['mean']).statistic
            tmax, tmean = topdec(sm, 'rmax'), topdec(sm, 'mean')
            res[f'maxmean_{per}_{w}_s{st}'] = dict(
                n_seg=int(len(d)), spearman=float(rho), jaccard_topdec=jacc(tmax, tmean),
                max_only=[int(x) for x in sorted(set(tmax) - set(tmean))],
                mean_only=[int(x) for x in sorted(set(tmean) - set(tmax))],
                n_gt_T=int(sm.gt_T.sum()), pct_gt_T=float(100 * sm.gt_T.sum() / len(d)),
                rmax_median=float(d.rmax.median()), rmax_max=float(d.rmax.max()), mean_median=float(d['mean'].median()))

# Q8 replication string 1 vs 2 (per period, primary window)
for per in PERIODS:
    w = PRIMARY_W
    a = segs[(per, w, 1)].rmax.values; b = segs[(per, w, 2)].rmax.values
    rho, p, n = circ_perm(a, b)
    res[f'repl_strings_{per}'] = dict(spearman=rho, p_circ=p, n=n)
    _, pr = priority(per, w)
    s2 = segs[(per, w, 2)].set_index('seg')
    same = [int(k) for k in pr if bool(s2.loc[k, 'gt_T'])]
    tol = [int(k) for k in pr if any(bool(s2.loc[j, 'gt_T']) for j in (k - 1, k, k + 1) if j in s2.index)]
    base = float(s2.gt_T.sum() / s2.rmax.notna().sum())
    base_tol = float(np.mean([any(bool(s2.loc[j, 'gt_T']) for j in (k - 1, k, k + 1) if j in s2.index)
                              for k in s2.index if np.isfinite(s2.loc[k, 'rmax'])]))
    res[f'repl_priority_s2_{per}'] = dict(n_priority=len(pr), replicated_same=same, rate_same=len(same) / max(len(pr), 1),
                                         base_rate_same=base, replicated_pm1=tol, rate_pm1=len(tol) / max(len(pr), 1),
                                         base_rate_pm1=base_tol)

if 'P1' in PERIODS and 'P2' in PERIODS:
    w = PRIMARY_W
    a = segs[('P1', w, 1)].rmax.values; b = segs[('P2', w, 1)].rmax.values
    rho, p, n = circ_perm(a, b)
    res['repl_periods_s1'] = dict(spearman=rho, p_circ=p, n=n)
    _, pr = priority('P1', w)
    q = segs[('P2', w, 1)].set_index('seg')
    same = [int(k) for k in pr if bool(q.loc[k, 'gt_T'])]
    res['repl_priority_P2'] = dict(replicated_same=same, rate_same=len(same) / max(len(pr), 1),
                                   base_rate_same=float(q.gt_T.sum() / q.rmax.notna().sum()))

# Q9 smoothing sensitivity
for per in PERIODS:
    base = res[f'priority_{per}_{PRIMARY_W}']['priority']
    for w in (100, 400):
        res[f'sens_{per}_{w}'] = dict(jaccard_vs_200=jacc(base, res[f'priority_{per}_{w}']['priority']))

# Save
for (per, w, st), sm in segs.items():
    sm.to_csv(f'seg_{per}_{w}_s{st}{TAG}.csv', index=False)
for (per, w, st), (raw, sm_, g) in prof.items():
    pd.DataFrame(dict(km=GRID, dv_interp=raw, dv_smooth=sm_, grad_mm_per_100m=g)).to_csv(f'prof_{per}_{w}_s{st}{TAG}.csv', index=False)
json.dump(res, open(f'phase2_results_{"_".join(PERIODS)}{TAG}.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
