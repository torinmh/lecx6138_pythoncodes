"""Phase 3 - RQ2 hazard coincidence (pre-registered rules S1-S9)."""
import json
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

GRID = np.round(np.arange(0, 106.0, 0.02), 2) + 0.01      # 5,300 cell centres, km 0-106
SEGOF = np.floor(GRID).astype(int)
PR = [18, 21, 96, 102, 104, 105]

def class_profile(pts, v3, col):
    m = pts.merge(v3[['POINT_X', 'POINT_Y', col]].round({'POINT_X': 7, 'POINT_Y': 7}),
                  left_on=[pts.POINT_X.round(7), pts.POINT_Y.round(7)], right_on=['POINT_X', 'POINT_Y'],
                  how='left', suffixes=('', '_v3'))
    assert m[col].notna().sum() > 0.99 * len(pts) - 10, 'merge failed'
    m = m[m[col].isin([1, 2, 3])].sort_values('km')
    idx = np.clip(np.searchsorted(m.km.values, GRID), 1, len(m) - 1)
    near = np.where(np.abs(m.km.values[idx - 1] - GRID) < np.abs(m.km.values[idx] - GRID), idx - 1, idx)
    return m[col].values[near].astype(int), m

def seg_class(prof):
    out = {}
    for k in range(106):
        c = prof[SEGOF == k]; v, n = np.unique(c, return_counts=True)
        out[k] = (int(v[n.argmax()]), float(1 - n.max() / n.sum()))
    return out

def stat(metric, cls, ranked):
    a = np.array([metric[k] for k in ranked if cls[k][0] == 3]); b = np.array([metric[k] for k in ranked if cls[k][0] == 2])
    if len(a) < 3 or len(b) < 3: return None
    return np.median(a) - np.median(b), len(a), len(b), a, b

def run(segfile, prof, label, metric_col='rmax', exclude_boundary=False, base_cls=None, priority=None):
    seg = pd.read_csv(segfile).set_index('seg')
    cls = seg_class(prof)
    ranked = [k for k in seg.index if np.isfinite(seg.loc[k, metric_col])]
    if exclude_boundary: ranked = [k for k in ranked if cls[k][1] < 0.10]
    metric = seg[metric_col].to_dict()
    obs = stat(metric, cls, ranked)
    d_obs, n3, n2, a, b = obs
    U = mannwhitneyu(a, b).statistic; rbc = 2 * U / (n3 * n2) - 1
    null, skipped, pc_null = [], 0, []
    for sh in range(250, 5050 + 1):               # 5.00 km .. 101.00 km in 20 m steps
        cs = seg_class(np.roll(prof, sh)); r = stat(metric, cs, ranked)
        if r is None: skipped += 1; continue
        null.append(r[0])
        if priority: pc_null.append(sum(cs[k][0] == 3 for k in priority))
    null = np.array(null)
    res = dict(label=label, n_class3=n3, n_class2=n2, median_class3=float(np.median(a)), median_class2=float(np.median(b)),
               delta=float(d_obs), rank_biserial=float(rbc), n_shifts=int(len(null)), skipped=skipped,
               p_two=float((np.abs(null) >= abs(d_obs) - 1e-12).mean()), p_one_c3_gt_c2=float((null >= d_obs - 1e-12).mean()))
    if priority:
        pc = sum(cls[k][0] == 3 for k in priority); pc_null = np.array(pc_null)
        res.update(priority_in_c3=int(pc), priority_n=len(priority), p_count_one=float((pc_null >= pc).mean()),
                   null_count_mean=float(pc_null.mean()))
    return res, cls

s1 = pd.read_csv('pts_s1.csv'); s2 = pd.read_csv('pts_s2.csv')
v1 = pd.read_csv('../data/A1v3.csv', encoding='utf-8-sig'); v2 = pd.read_csv('../data/A2v3.csv', encoding='utf-8-sig')
is1, m1 = class_profile(s1, v1, 'Is4550_yamal'); ic1, _ = class_profile(s1, v1, 'Ic4550_yamal')
is2, _ = class_profile(s2, v2, 'Is4550_yamal_1')

R = {}
R['primary'], cls1 = run('seg_P1_200_s1.csv', is1, 'P1 s1 200 m robust max (PRIMARY)', priority=PR)
R['mean'], _ = run('seg_P1_200_s1.csv', is1, 'P1 s1 200 m mean |g|', metric_col='mean')
R['no_boundary'], _ = run('seg_P1_200_s1.csv', is1, 'P1 s1 200 m, boundary segs excluded', exclude_boundary=True)
R['string2'], _ = run('seg_P1_200_s2.csv', is2, 'P1 s2 200 m (string-2 Is profile)')
R['P2'], _ = run('seg_P2_200_s1.csv', is1, 'P2 s1 200 m')
R['w100'], _ = run('seg_P1_100_s1.csv', is1, 'P1 s1 100 m')
R['w400'], _ = run('seg_P1_400_s1.csv', is1, 'P1 s1 400 m')
R['gap100'], _ = run('seg_P1_200_s1_gap100.csv', is1, 'P1 s1 200 m gap-bridged (post hoc)')

# descriptives
seg = pd.read_csv('seg_P1_200_s1.csv').set_index('seg')
tab = pd.DataFrame([dict(seg=k, Is=cls1[k][0], Is_minority=round(cls1[k][1], 3), ranked=bool(np.isfinite(seg.rmax[k])),
                         Ic=seg_class(ic1)[k][0]) for k in range(106)])
tab['boundary'] = tab.Is_minority >= 0.10
c3 = np.where(is1 == 3)[0]
R['Is_profile'] = dict(class3_km=[float(GRID[c3].min() - 0.01), float(GRID[c3].max() + 0.01)],
                       class3_cells=int(len(c3)), class3_contiguous=bool(np.all(np.diff(c3) == 1)),
                       boundary_segments=tab[tab.boundary].seg.tolist(),
                       segs_class3=int((tab.Is == 3).sum()), segs_class2=int((tab.Is == 2).sum()),
                       ranked_share_class3=float(tab[tab.Is == 3].ranked.mean()), ranked_share_class2=float(tab[tab.Is == 2].ranked.mean()))
ic3 = tab[tab.Ic == 3].seg.tolist()
R['Ic'] = dict(segments_class3=ic3, ranked_class3=[k for k in ic3 if tab.ranked[k]],
               rmax_class3=[round(float(seg.rmax[k]), 2) for k in ic3 if tab.ranked[k]],
               Ic3_km=float((ic1 == 3).sum() * 0.02))
# coherence per class (8x12-day median as in Task 3, string 1 imaged points)
cc = [c for c in s1.columns if c.endswith('_corr') and c[1:9] != c[10:18] and
      (pd.to_datetime(c[10:18]) - pd.to_datetime(c[1:9])).days == 12]
s1['coh12'] = s1[cc].median(axis=1)
s1['seg'] = np.floor(s1.km).astype(int)
s1['Is'] = s1.seg.map(tab.set_index('seg').Is)
im = s1[s1.F20250714_20250726_lv_theta.notna() & (s1.km < 106)]
R['coherence_by_class'] = im.groupby('Is').coh12.median().round(3).to_dict()
R['valid_P1_by_class'] = (100 * im.groupby('Is').valid_P1.mean()).round(1).to_dict()
tab.to_csv('phase3_segment_classes.csv', index=False)
json.dump(R, open('phase3_results.json', 'w'), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
