"""Task 2 - Sentinel-1 burst availability over pilot Stretch A (Bovanenkovo-Ukhta P0737, Yamal onshore).

Run on your own PC (needs internet; no Earthdata login needed for searching):
    pip install asf_search shapely pandas openpyxl
    python 01_task2_s1_search.py Stretch_A.geojson

Outputs (same folder):
    s1_bursts_all.csv         every burst acquisition intersecting the stretch (one row per burst per date)
    s1_track_summary.xlsx     per track/season: scenes (dates), bursts needed, % of stretch covered, revisit, platforms
    s1_bursts_footprints.geojson  one footprint per burst ID (load into ArcGIS: JSON To Features)
Search window = 1 Jun - 15 Oct each year (deliberately wide); the snow-free window is applied afterwards.
"""
import sys, json
import numpy as np, pandas as pd
import asf_search as asf
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

GEOJSON = sys.argv[1] if len(sys.argv) > 1 else "Stretch_A.geojson"
YEARS = [2024, 2025, 2026]
WINDOW = ("06-01", "10-15")

line = shape(json.load(open(GEOJSON))["features"][0]["geometry"])
aoi_wkt = line.simplify(0.002, preserve_topology=True).wkt   # ~100-200 m tolerance, only for the search query

rows, foot = [], {}
for y in YEARS:
    res = asf.search(platform=asf.PLATFORM.SENTINEL1, processingLevel="BURST",
                     beamMode="IW", polarization="VV",
                     intersectsWith=aoi_wkt,
                     start=f"{y}-{WINDOW[0]}T00:00:00Z", end=f"{y}-{WINDOW[1]}T23:59:59Z")
    print(y, "bursts returned:", len(res))
    for r in res:
        p = r.properties
        b = p.get("burst") or {}
        fid = b.get("fullBurstID")
        geom = shape(r.geometry)
        foot.setdefault(fid, geom)
        rows.append(dict(season=y, fullBurstID=fid, subswath=b.get("subswath"),
                         relativeOrbit=p.get("pathNumber"), flightDirection=p.get("flightDirection"),
                         platform=p.get("platform"), startTime=p.get("startTime"),
                         polarization=p.get("polarization"), sceneName=p.get("sceneName")))

df = pd.DataFrame(rows)
if df.empty:
    sys.exit("No bursts found - check the GeoJSON and internet connection.")
df["startTime"] = pd.to_datetime(df.startTime, utc=True)
df["date"] = df.startTime.dt.date
df.sort_values(["relativeOrbit", "fullBurstID", "startTime"]).to_csv("s1_bursts_all.csv", index=False)

# per track: coverage of the stretch by that track's bursts, and acquisitions per season
summ = []
for (orb, fd), g in df.groupby(["relativeOrbit", "flightDirection"]):
    ids = sorted(g.fullBurstID.unique())
    cov = line.intersection(unary_union([foot[i] for i in ids])).length / line.length * 100
    for y, gy in g.groupby("season"):
        dates = sorted(gy.date.unique())
        # a date counts as a full scene only if ALL of the track's bursts were acquired that day
        full = [d for d in dates if set(gy[gy.date == d].fullBurstID) >= set(ids)]
        gaps = np.diff(pd.to_datetime(full)).astype("timedelta64[D]").astype(int) if len(full) > 1 else []
        summ.append(dict(relativeOrbit=orb, flightDirection=fd, season=y,
                         subswaths=",".join(sorted(g.subswath.dropna().unique())),
                         n_bursts=len(ids), pct_stretch_covered=round(cov, 1),
                         n_dates_any=len(dates), n_dates_full_coverage=len(full),
                         first=min(full) if full else None, last=max(full) if full else None,
                         median_revisit_days=float(np.median(gaps)) if len(gaps) else None,
                         platforms=",".join(sorted(gy.platform.unique())),
                         burst_ids=";".join(ids)))
S = pd.DataFrame(summ).sort_values(["season", "n_dates_full_coverage"], ascending=[True, False])
with pd.ExcelWriter("s1_track_summary.xlsx") as w:
    S.to_excel(w, sheet_name="track_summary", index=False)
    df.assign(startTime=df.startTime.dt.tz_localize(None)).to_excel(w, sheet_name="all_bursts", index=False)

fc = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "geometry": mapping(g),
     "properties": {"fullBurstID": i,
                    "relativeOrbit": int(df[df.fullBurstID == i].relativeOrbit.iloc[0]),
                    "flightDirection": df[df.fullBurstID == i].flightDirection.iloc[0],
                    "subswath": df[df.fullBurstID == i].subswath.iloc[0]}} for i, g in foot.items()]}
json.dump(fc, open("s1_bursts_footprints.geojson", "w"))
print(S.drop(columns="burst_ids").to_string(index=False))
