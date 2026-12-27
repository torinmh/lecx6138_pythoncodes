"""Phase 1 - cumulative vertical displacement per sub-period (pre-registered rules R1-R9).
Inputs: A1.csv (string 1, A_pts20), A2.csv (string 2, A2_pts20), Stretch_A.geojson.
Outputs: pts_s1.csv, pts_s2.csv (per-point km, validity, per-pair d_v, P1/P2/season d_v),
         phase1_pairs.csv, phase1_coverage_km.csv, phase1_summary.json
"""
import json, sys
import numpy as np, pandas as pd
from shapely.geometry import shape, Point
from shapely.ops import transform
from pyproj import Transformer

D = sys.argv[1] if len(sys.argv) > 1 else '../data'
LAM = 299792458.0 / 5.405e9          # 0.0554658 m (nominal S1 C-band)
K = LAM / (4 * np.pi) * 1000.0       # mm per radian
P1 = ['20250714_20250726', '20250726_20250807', '20250807_20250819']
P2 = ['20250831_20250912', '20250912_20250924', '20250924_20251006']
BRIDGE = '20250819_20250831'
PAIRS = P1 + [BRIDGE] + P2
LVT = 'F20250714_20250726_lv_theta'

# --- km along Stretch_A (UTM 42N, scaled to geodesic length) ---
gj = json.load(open(f'{D}/Stretch_A.geojson'))
feat = gj['features'][0]
tr = Transformer.from_crs(4326, 32642, always_xy=True)
line = transform(tr.transform, shape(feat['geometry']))
scale = feat['properties']['km_geo'] / (line.length / 1000.0)

def load(fn, s):
    d = pd.read_csv(f'{D}/{fn}', encoding='utf-8-sig')
    x, y = tr.transform(d.POINT_X.values, d.POINT_Y.values)
    d['km'] = [line.project(Point(a, b)) / 1000.0 * scale for a, b in zip(x, y)]
    d['string'] = s
    return d.sort_values('km').reset_index(drop=True)

s1, s2 = load('A1.csv', 1), load('A2.csv', 2)
imaged = lambda d: d[LVT].notna() & (d.km <= 106.0)

pair_rows = {}
for p in PAIRS:
    c, u, cc = f'F{p}_corr', f'F{p}_unw_phase', f'F{p}_conncomp'
    stats = {}
    for d in (s1, s2):
        im = imaged(d)
        ok_corr = d[c] >= 0.5
        ok_cc = d[cc].notna() & (d[cc] != 0)
        ok_unw = np.isfinite(d[u]) & (d[u] != 0)
        d[f'pre_{p}'] = im & ok_corr & ok_cc & ok_unw
        stats[d.string[0]] = dict(n_imaged=int(im.sum()),
                                  fail_corr=int((im & ~ok_corr).sum()),
                                  fail_cc=int((im & ~ok_cc).sum()),
                                  fail_unw=int((im & ~ok_unw).sum()))
    both = pd.concat([s1.loc[s1[f'pre_{p}'], cc], s2.loc[s2[f'pre_{p}'], cc]])
    labs = both.value_counts()
    dom = labs.index[0]
    allcc = pd.concat([s1.loc[imaged(s1) & s1[cc].notna() & (s1[cc] != 0), cc],
                       s2.loc[imaged(s2) & s2[cc].notna() & (s2[cc] != 0), cc]])
    dom_share = float((allcc == dom).mean())
    for d in (s1, s2):
        d[f'v_{p}'] = d[f'pre_{p}'] & (d[cc] == dom)
    ref = s1.loc[s1[f'v_{p}'], u].median()
    for d in (s1, s2):
        th = np.pi / 2 - d[LVT]
        dlos = -K * (d[u] - ref)                      # +ve towards sensor
        d[f'dlos_{p}'] = np.where(d[f'v_{p}'], dlos, np.nan)
        d[f'dv_{p}'] = np.where(d[f'v_{p}'], dlos / np.cos(th), np.nan)
    # R8 unwrapping-jump diagnostic (adjacent valid points along string 1 & 2)
    jumps = {}
    for d in (s1, s2):
        v = d[d[f'v_{p}']]
        dk = np.diff(v.km.values) * 1000
        dd = np.abs(np.diff(v[f'dlos_{p}'].values))
        adj = dk <= 25
        j = adj & (dd > LAM * 1000 / 4)
        jumps[int(d.string[0])] = dict(n_adjacent=int(adj.sum()), n_jumps=int(j.sum()),
                                       km=[round(k, 2) for k in v.km.values[1:][j][:20]])
    pair_rows[p] = dict(labels=labs.to_dict(), dominant=float(dom), dom_share_of_cc=dom_share,
                        ref_phase=float(ref), valid_s1=int(s1[f'v_{p}'].sum()), valid_s2=int(s2[f'v_{p}'].sum()),
                        n_imaged_s1=stats[1]['n_imaged'], loss_s1=stats[1], loss_s2=stats[2], jumps=jumps)

def cum(d, pairs, name):
    v = np.logical_and.reduce([d[f'v_{p}'] for p in pairs])
    d[f'valid_{name}'] = v & imaged(d)
    d[f'dv_{name}'] = np.where(d[f'valid_{name}'], sum(d[f'dv_{p}'].fillna(0) for p in pairs), np.nan)

for d in (s1, s2):
    cum(d, P1, 'P1'); cum(d, P2, 'P2'); cum(d, PAIRS, 'SEAS')
    d['seg'] = np.floor(d.km).astype(int)
    d['inc_deg'] = np.degrees(np.pi / 2 - d[LVT])

# R7 coverage per km segment
cov = []
for d in (s1, s2):
    im = d[imaged(d)]
    g = im.groupby('seg')
    for k in range(106):
        if k not in g.groups:
            cov.append(dict(string=int(d.string[0]), seg=k, n=0, pct_P1=np.nan, pct_P2=np.nan)); continue
        gg = g.get_group(k)
        cov.append(dict(string=int(d.string[0]), seg=k, n=len(gg),
                        pct_P1=100 * gg.valid_P1.mean(), pct_P2=100 * gg.valid_P2.mean()))
cov = pd.DataFrame(cov)
def flag(p): return np.where(p >= 80, 'high', np.where(p >= 50, 'medium', 'low'))
cov['conf_P1'] = flag(cov.pct_P1.fillna(0)); cov['conf_P2'] = flag(cov.pct_P2.fillna(0))

summ = dict(lambda_m=LAM, km_scale=scale,
            inc_deg=dict(min=float(s1.inc_deg.min()), max=float(s1.inc_deg.max())),
            lv_theta_deg=dict(min=float(np.degrees(s1[LVT].min())), max=float(np.degrees(s1[LVT].max()))))
for name in ['P1', 'P2', 'SEAS']:
    for d in (s1, s2):
        n_im = int(imaged(d).sum()); v = d[f'dv_{name}'].dropna()
        summ[f'{name}_s{int(d.string[0])}'] = dict(
            n_imaged=n_im, n_valid=int(len(v)), pct_valid=100 * len(v) / n_im,
            median=float(v.median()), p5=float(v.quantile(.05)), p95=float(v.quantile(.95)),
            spread_p5_p95=float(v.quantile(.95) - v.quantile(.05)),
            min=float(v.min()), max=float(v.max()))
# R9(d): per-km P1 profile correlation string 1 vs 2
k1 = s1.groupby('seg').dv_P1.median(); k2 = s2.groupby('seg').dv_P1.median()
j = pd.concat([k1, k2], axis=1, keys=['a', 'b']).dropna()
summ['P1_perkm_r_s1_s2'] = float(j.a.corr(j.b)); summ['P1_perkm_n'] = int(len(j))
k1 = s1.groupby('seg').dv_P2.median(); k2 = s2.groupby('seg').dv_P2.median()
j = pd.concat([k1, k2], axis=1, keys=['a', 'b']).dropna()
summ['P2_perkm_r_s1_s2'] = float(j.a.corr(j.b))
k1 = s1.groupby('seg').dv_P1.median(); k2 = s1.groupby('seg').dv_P2.median()
j = pd.concat([k1, k2], axis=1, keys=['a', 'b']).dropna()
summ['s1_perkm_r_P1_P2'] = float(j.a.corr(j.b))

# R8 seam: string 1 P1/P2 robust noise and largest step in km 4.2-11.3 vs elsewhere
for name in ['P1', 'P2']:
    v = s1[s1[f'valid_{name}']]
    dk = np.diff(v.km.values) * 1000; dd = np.diff(v[f'dv_{name}'].values); kk = v.km.values[1:]
    adj = dk <= 25
    sig = 1.4826 * np.median(np.abs(dd[adj] - np.median(dd[adj])))
    seam = adj & (kk >= 4.2) & (kk <= 11.3)
    # lv_theta discontinuity: largest |d lv_theta| step
    lv = s1[s1[LVT].notna()]
    dl = np.abs(np.diff(lv[LVT].values)); kl = lv.km.values[1:]
    summ[f'seam_{name}'] = dict(robust_sigma_20m=float(sig), max_step_seam=float(np.abs(dd[seam]).max()),
                                n_steps_gt3sig_seam=int((np.abs(dd[seam]) > 3 * sig).sum()), n_seam=int(seam.sum()),
                                frac_gt3sig_seam=float((np.abs(dd[seam]) > 3 * sig).mean()),
                                frac_gt3sig_elsewhere=float((np.abs(dd[adj & ~seam]) > 3 * sig).mean()),
                                lv_theta_max_step_deg=float(np.degrees(dl.max())), lv_theta_max_step_km=float(kl[dl.argmax()]))

s1.to_csv('pts_s1.csv', index=False); s2.to_csv('pts_s2.csv', index=False)
cov.to_csv('phase1_coverage_km.csv', index=False)
json.dump(dict(summary=summ, pairs=pair_rows), open('phase1_summary.json', 'w'), indent=1, default=str)
print(json.dumps(summ, indent=1))
for p, r in pair_rows.items():
    print(p, 'dom', r['dominant'], 'share %.3f' % r['dom_share_of_cc'], 'labels', r['labels'],
          'valid s1 %d/%d' % (r['valid_s1'], r['n_imaged_s1']), 'loss', r['loss_s1'],
          'jumps', {k: (v['n_jumps'], v['n_adjacent']) for k, v in r['jumps'].items()})
