"""Task 3 - InSAR feasibility gate (Figure 2 step 3): coherence, connected components and phase closure
along the case-study route.

Re-written 27 Dec 2026 from the 30 Nov analysis; the 30 Nov code was run interactively and not saved.
This version reproduces the centreline and string-2 figures reported for Task 3.
The +/-100 m corridor columns need A_corr_samples.csv (pass its path as argv[2]; skipped if absent).

Usage: python 04_task3_coherence.py [data_dir] [A_corr_samples.csv]
Inputs (data_dir, default ../data): A1.csv (= A_pts20_samples.csv, string 1, 20 m points x 36 rasters),
        A2.csv (= A2_pts20_samples.csv, string 2 x 12 corr), Stretch_A.geojson.
Outputs: task3_pair_table.csv, task3_summary.json (and printed summary).
"""
import json, sys
import numpy as np, pandas as pd
from shapely.geometry import shape, Point
from shapely.ops import transform
from pyproj import Transformer

D = sys.argv[1] if len(sys.argv) > 1 else '../data'
CORR = sys.argv[2] if len(sys.argv) > 2 else None
DATES = ['20250702', '20250714', '20250726', '20250807', '20250819', '20250831', '20250912', '20250924', '20251006']
P12 = [f'{DATES[i]}_{DATES[i+1]}' for i in range(8)]
PLONG = ['20250702_20250726', '20250807_20250831', '20250702_20250807', '20250702_20250819']
PAIRS = P12 + PLONG
DAYS = dict(zip(PAIRS, [12] * 8 + [24, 24, 36, 48]))
IS_BOUNDARY_KM = 24.8                     # Is class 3 / class 2 boundary on Stretch_A (from ArcGIS overlay)
SEAM = (4.2, 11.3)                        # IW1/IW2 overlap along the route (km)

gj = json.load(open(f'{D}/Stretch_A.geojson')); feat = gj['features'][0]
tr = Transformer.from_crs(4326, 32642, always_xy=True)
line = transform(tr.transform, shape(feat['geometry']))
scale = feat['properties']['km_geo'] / (line.length / 1000.0)

def load(fn):
    d = pd.read_csv(f'{D}/{fn}', encoding='utf-8-sig')
    x, y = tr.transform(d.POINT_X.values, d.POINT_Y.values)
    d['km'] = [line.project(Point(a, b)) / 1000.0 * scale for a, b in zip(x, y)]
    return d.sort_values('km').reset_index(drop=True)

s1, s2 = load('A1.csv'), load('A2.csv')            # string-2 points projected onto the string-1 line
c = lambda p: f'F{p}_corr'
img1 = s1[[c(p) for p in P12]].notna().all(axis=1); a = s1[img1].copy()   # imaged = sampled in all 8 x 12-day pairs
img2 = s2[[c(p) for p in P12]].notna().all(axis=1); b = s2[img2].copy()
S = {'n_points': len(s1), 'n_imaged': int(img1.sum()), 'imaged_km_max': round(a.km.max(), 1)}

# --- per-pair table ---
rows = []
for p in PAIRS:
    v = a[c(p)]; cc = a[f'F{p}_conncomp'].fillna(0)
    r = dict(pair=p, days=DAYS[p], median=v.median(), pct_ge05=100 * (v >= 0.5).mean(),
             pct_ge07=100 * (v >= 0.7).mean(), pct_conncomp=100 * (cc > 0).mean())
    rows.append(r)
tab = pd.DataFrame(rows)

# corridor (optional)
if CORR:
    cp = pd.read_csv(CORR, encoding='utf-8-sig')
    for p in PAIRS:
        col = [k for k in cp.columns if p in k and k.endswith('corr')]
        if col:
            v = cp[col[0]].dropna()
            tab.loc[tab.pair == p, 'corridor_median'] = v.median()
            tab.loc[tab.pair == p, 'corridor_pct_ge05'] = 100 * (v >= 0.5).mean()
tab.round(3).to_csv('task3_pair_table.csv', index=False)
print(tab.round(3).to_string(index=False))

# --- criterion (ii): per-location median of the 8 x 12-day pairs ---
a['m12'] = a[[c(p) for p in P12]].median(axis=1)
S['median_m12'] = round(a.m12.median(), 3)
S['pct_ge05'] = round(100 * (a.m12 >= 0.5).mean(), 1)
S['pct_ge07'] = round(100 * (a.m12 >= 0.7).mean(), 1)
a['seg'] = np.floor(a.km).astype(int)
segm = a.groupby('seg').m12.median()
S['pct_1km_segs_ge05'] = round(100 * (segm >= 0.5).mean(), 1)

def window_pct(col, start, width=30.0):
    w = a[(a.km >= start) & (a.km < start + width)][col]
    return 100 * (w >= 0.5).mean()
starts = np.arange(0, 75.0 + 1e-9, 0.5)          # windows km 0-30 ... km 75-105
win = pd.Series([window_pct('m12', s0) for s0 in starts], index=starts)
S['window_best'] = [round(win.max(), 1), float(win.idxmax())]
S['window_worst'] = [round(win.min(), 1), float(win.idxmin())]
bw = win[win.index <= 24.5]
S['boundary_windows_range'] = [round(bw.min(), 1), round(bw.max(), 1), float(bw.idxmax())]
S['per_pair_best_window'] = {p: round(max(window_pct(c(p), s0) for s0 in starts), 1) for p in P12}

# --- temporal decay ---
S['decay_median_by_days'] = {int(d): round(float(g['median'].median()), 2) for d, g in tab.groupby('days')}

# --- northern sensitivity and Is class blocks ---
for lo, hi in [(0, 5), (0, 10), (10, 106)]:
    w = a[(a.km >= lo) & (a.km < hi)].m12
    S[f'km{lo}_{hi}'] = [round(w.median(), 2), round(100 * (w >= 0.5).mean(), 1)]
for name, m in [('Is_class3', a.km < IS_BOUNDARY_KM), ('Is_class2', a.km >= IS_BOUNDARY_KM)]:
    w = a[m].m12; S[name] = [round(w.median(), 2), round(100 * (w >= 0.5).mean(), 1)]

# --- criterion (iii): phase closure (points in a connected component in all three pairs) ---
def closure(d1, d2, d3):
    p12, p23, p13 = f'{d1}_{d2}', f'{d2}_{d3}', f'{d1}_{d3}'
    ok = np.ones(len(a), bool)
    for p in (p12, p23, p13):
        ok &= (a[f'F{p}_conncomp'].fillna(0) > 0).values & a[f'F{p}_unw_phase'].notna().values
    u = lambda p: a.loc[ok, f'F{p}_unw_phase'].values
    dev = u(p12) + u(p23) - u(p13)
    dev = dev - np.median(dev)                         # each interferogram has an arbitrary reference
    return dict(n=int(ok.sum()), pct_gt_pi=round(100 * np.mean(np.abs(dev) > np.pi), 1),
                median_abs_dev=round(float(np.median(np.abs(dev))), 2))
S['closure_0702_0714_0726'] = closure('20250702', '20250714', '20250726')
S['closure_0807_0819_0831'] = closure('20250807', '20250819', '20250831')

# --- subswath seam: largest 20 m phase step in the overlap vs 99.9th percentile elsewhere ---
good = [p for p in P12 if tab.set_index('pair').loc[p, 'median'] >= 0.6]
seam = {}
for p in good:
    u = a[f'F{p}_unw_phase'].values; step = np.abs(np.diff(u)); km = a.km.values[1:]
    inz = (km >= SEAM[0]) & (km <= SEAM[1])
    seam[p] = [round(float(np.nanmax(step[inz])), 1), round(float(np.nanpercentile(step[~inz], 99.9)), 1)]
S['seam_max_step_vs_p999_elsewhere'] = seam

# --- string 2 consistency ---
b['m12'] = b[[c(p) for p in P12]].median(axis=1)
b['seg'] = np.floor(b.km).astype(int)
S['string2'] = [round(b.m12.median(), 3), round(100 * (b.m12 >= 0.5).mean(), 1)]
j = pd.concat([segm, b.groupby('seg').m12.median()], axis=1, keys=['s1', 's2']).dropna()
S['string2_per_km_r'] = [round(float(j.s1.corr(j.s2)), 2), len(j)]

json.dump(S, open('task3_summary.json', 'w'), indent=1)
print(json.dumps(S, indent=1))
