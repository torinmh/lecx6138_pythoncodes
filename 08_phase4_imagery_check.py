"""Phase 4 - blind imagery check: control selection, data-side risk checks and Fisher tests.

Re-written 27 Dec 2026 from the pre-registered Phase 4 procedure; the original analysis was run
interactively on 1 Dec and not saved as a script. Rerunning this file reproduces the 1 Dec outputs:
the same 18 control segments, peak locations and test results.

Usage (run in the folder holding the Phase 1-2 outputs):
    python 08_phase4_imagery_check.py select    # writes phase4_blind_sites_regenerated.csv (selection check)
    python 08_phase4_imagery_check.py analyse   # reads phase4_unblinded.csv, prints all Phase 4 statistics
Inputs: seg_P1_200_s1.csv, prof_P1_200_s1.csv, pts_s1.csv (from 05/06), phase4_blind_key.csv (site codes),
        phase4_unblinded.csv (the completed blind sheet joined to the key).
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

SEED = 20261201
PRIORITY = [104, 96, 105, 21, 102, 18]          # Phase 2 priority segments (string 1, P1, 200 m)
N_CONTROL = 18
P1 = ['20250714_20250726', '20250726_20250807', '20250807_20250819']


def peak_km(prof, s):
    w = prof[(prof.km >= s) & (prof.km < s + 1)].dropna(subset=['grad_mm_per_100m'])
    return float(w.loc[w.grad_mm_per_100m.abs().idxmax(), 'km'])


def select():
    seg = pd.read_csv('seg_P1_200_s1.csv'); prof = pd.read_csv('prof_P1_200_s1.csv')
    pts = pd.read_csv('pts_s1.csv')
    # pool: ranked segments not within +/-1 segment of a priority segment
    pool = [s for s in seg[seg.rmax.notna()].seg if all(abs(s - p) > 1 for p in PRIORITY)]
    ctrl = [int(s) for s in np.random.default_rng(SEED).choice(pool, N_CONTROL, replace=False)]
    rows = []
    for g, segs in (('priority', PRIORITY), ('control', ctrl)):
        for s in segs:
            k = peak_km(prof, s); i = (pts.km - k).abs().idxmin()
            rows.append(dict(seg=s, group=g, peak_km=round(k, 2),
                             lon=round(pts.POINT_X[i], 5), lat=round(pts.POINT_Y[i], 5)))
    out = pd.DataFrame(rows)
    key = pd.read_csv('phase4_blind_key.csv')       # site codes S01-S24 were assigned at random on 1 Dec
    out = out.merge(key[['seg', 'site']], on='seg', how='left').sort_values('site')
    out.to_csv('phase4_blind_sites_regenerated.csv', index=False)
    same = set(ctrl) == set(key[key.group == 'control'].seg)
    print(f'{len(pool)} candidate segments; controls = {sorted(ctrl)}')
    print('matches phase4_blind_key.csv:', same)


def fisher(a, b, label):
    # a, b: boolean Series for priority and control sites
    t = [[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]]
    p = fisher_exact(t, alternative='greater')[1]
    print(f'{label:45s} priority {t[0][0]}/{len(a)}  control {t[1][0]}/{len(b)}  one-sided p = {p:.4f}')
    return p


def analyse():
    u = pd.read_csv('phase4_unblinded.csv')
    pr, co = u.group == 'priority', u.group == 'control'
    notes = u.notes.fillna('').str.lower(); ftype = u.feature_type.fillna('').str.lower()
    print('PRE-REGISTERED')
    fisher((u.feature_within_200m == 'Y')[pr], (u.feature_within_200m == 'Y')[co], 'feature within 200 m')
    print('EXPLORATORY: recorded feature types')
    for t in ['lake', 'river', 'slope', 'row', 'infrastructure']:
        h = ftype.str.contains(t); fisher(h[pr], h[co], f'type: {t}')
    far = u.peak_km >= 60; h = ftype.str.contains('lake')
    print(f'lake at km >= 60: priority {int(h[pr & far].sum())}/{int((pr & far).sum())}, '
          f'control {int(h[co & far].sum())}/{int((co & far).sum())}')
    print('POST HOC coding of the blind notes (categories chosen after unblinding)')
    slump = notes.str.contains('slump')
    grey = notes.str.contains('grey|gray|discolour|discolor|cream|pale')
    p1 = fisher(slump[pr], slump[co], 'slumping at lake margins')
    p2 = fisher(grey[pr], grey[co], 'grey / pale / discoloured ground')
    print(f'Bonferroni (x8 comparisons): slumping {min(1, 8*p1):.3f}, grey {min(1, 8*p2):.4f}')

    # detection-bias check: P1 coherence (median of the three P1 pairs at each point)
    pts = pd.read_csv('pts_s1.csv')
    pts['c1'] = pts[[f'F{p}_corr' for p in P1]].median(axis=1)
    segc = pts.groupby('seg').c1.median()
    a, b = segc.reindex(u.seg[pr]).values, segc.reindex(u.seg[co]).values
    print(f'segment P1 coherence median: priority {np.median(a):.2f} vs control {np.median(b):.2f}, '
          f'Mann-Whitney p = {mannwhitneyu(a, b).pvalue:.2f}')
    near = lambda k: pts[(pts.km - k).abs() <= 0.2].c1.median()
    a = np.array([near(k) for k in u.peak_km[pr]]); b = np.array([near(k) for k in u.peak_km[co]])
    print(f'coherence within 200 m of peak: priority {np.median(a):.2f} vs control {np.median(b):.2f}, '
          f'Mann-Whitney p = {mannwhitneyu(a, b).pvalue:.2f}')


if __name__ == '__main__':
    {'select': select, 'analyse': analyse}[sys.argv[1] if len(sys.argv) > 1 else 'analyse']()
