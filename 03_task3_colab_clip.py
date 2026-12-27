"""Task 3 - fetch the HyP3 products cloud-to-cloud in Google Colab, keep only the layers needed,
clip them to the Stretch A area, and save small GeoTIFFs to Google Drive for ArcGIS.

In Colab:
    1) upload this file and Stretch_A.geojson (Files panel)
    2) !pip install -q hyp3_sdk rasterio
    3) %run 03_task3_colab_clip.py
The Earthdata login is typed at run time (input/getpass); no credentials are stored in this file.
Output: Google Drive  MyDrive/BU64_2025_clip/
    <ref>_<sec>_corr.tif, _unw_phase.tif, _conncomp.tif, _water_mask.tif, _lv_theta.tif (clipped, deflate-compressed)
    <ref>_<sec>.txt / README (HyP3 parameter files), pairs_summary.csv
Clip box = Stretch A extent + ~3-4 km margin (0.10 deg lon, 0.03 deg lat), in each raster's own CRS (no resampling).
"""
import os, re, csv, json, glob, shutil, zipfile, getpass, datetime as dt
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from hyp3_sdk import HyP3, Batch
from google.colab import drive

PROJECT = "BU64_2025"
WORK = "/content/work"
drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/BU64_2025_clip"
os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)
LAYERS = ("_corr.tif", "_unw_phase.tif", "_conncomp.tif", "_water_mask.tif", "_lv_theta.tif")

# clip box from Stretch A (+ margin), WGS84
coords = json.load(open("Stretch_A.geojson"))["features"][0]["geometry"]["coordinates"]
lons, lats = [c[0] for c in coords], [c[1] for c in coords]
BOX = (min(lons) - 0.10, min(lats) - 0.03, max(lons) + 0.10, max(lats) + 0.03)
print("Clip box (lon/lat):", [round(v, 3) for v in BOX])

h = HyP3(username=input("Earthdata username: ").strip(), password=getpass.getpass("Earthdata password (hidden): "))
batch = Batch([j for j in h.find_jobs(name=PROJECT) if j.succeeded()])
print(f"{len(batch)} succeeded jobs found")

rows = []
for job in batch:
    for f in glob.glob(WORK + "/*"):
        shutil.rmtree(f) if os.path.isdir(f) else os.remove(f)
    zpath = Batch([job]).download_files(WORK)[0]
    zname = os.path.basename(str(zpath))
    d1, d2 = re.search(r"_(\d{8})_(\d{8})_", zname).groups()
    tag = f"{d1}_{d2}"
    bperp = ""
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            base = os.path.basename(m)
            if m.endswith((".txt", ".md")) and base:
                data = z.read(m)
                open(os.path.join(OUT, f"{tag}_{base}"), "wb").write(data)
                b = re.search(rb"Baseline:\s*([-\d.]+)", data)
                if b: bperp = b.group(1).decode()
            if m.endswith(LAYERS):
                src_path = z.extract(m, WORK)
                suffix = [s for s in LAYERS if m.endswith(s)][0]
                with rasterio.open(src_path) as src:
                    bx = transform_bounds("EPSG:4326", src.crs, *BOX, densify_pts=21)
                    win = from_bounds(*bx, transform=src.transform).round_offsets().round_lengths()
                    win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                    prof = src.profile.copy()
                    prof.update(width=win.width, height=win.height, transform=src.window_transform(win),
                                compress="deflate", predictor=2 if src.dtypes[0].startswith("float") else 1, tiled=True)
                    with rasterio.open(os.path.join(OUT, tag + suffix), "w", **prof) as dst:
                        dst.write(src.read(window=win))
                os.remove(src_path)
    days = (dt.datetime.strptime(d2, "%Y%m%d") - dt.datetime.strptime(d1, "%Y%m%d")).days
    rows.append(dict(pair=tag, reference=d1, secondary=d2, days=days, bperp_m=bperp, zip=zname))
    print(f"{tag}: {days} d, Bperp {bperp or '?'} m -> clipped layers saved")
    os.remove(zpath)

rows.sort(key=lambda r: (r["days"], r["reference"]))
with open(os.path.join(OUT, "pairs_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
tot = sum(os.path.getsize(p) for p in glob.glob(OUT + "/*")) / 1e6
print(f"\nDone: {len(rows)} pairs, {tot:.0f} MB in Google Drive / MyDrive / BU64_2025_clip")
