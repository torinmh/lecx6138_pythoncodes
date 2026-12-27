"""Task 3 - HyP3 multi-burst InSAR order for Stretch A (track 64 descending, 2025).

Usage (run in Google Colab with %run so the login prompts appear; or any Python with internet):
    !pip install -q asf_search hyp3_sdk
    %run 02_task3_hyp3_order.py plan        # find bursts, build the 12 jobs, save task3_jobs.json - submits NOTHING
    %run 02_task3_hyp3_order.py submit      # log in, show credits, submit the jobs in task3_jobs.json
    %run 02_task3_hyp3_order.py status      # pending / running / succeeded / failed counts
    %run 02_task3_hyp3_order.py download <folder>   # download finished products (zip)
The Earthdata login is typed at run time (input/getpass); no credentials are stored in this file.

Design:
  - Track 64 descending, Sentinel-1C, snow-free 2025 scenes 2 Jul - 6 Oct (12-day revisit, 9 dates).
  - One merged multi-burst interferogram per pair (INSAR_ISCE_MULTI_BURST): IW1 bursts 135973-135977
    + IW2 bursts 135972-135976 (10 bursts; IW2 offset by one burst along track, as HyP3 allows).
  - looks 5x1 = 20 m pixel spacing; water mask applied before unwrapping.
  - Pairs: 8 sequential 12-day pairs + 4 longer pairs for coherence decay (24, 24, 36, 48 d).
"""
import sys, json, getpass, datetime as dt

TRACK = 64
DATES = ["2025-07-02", "2025-07-14", "2025-07-26", "2025-08-07", "2025-08-19",
         "2025-08-31", "2025-09-12", "2025-09-24", "2025-10-06"]
BURSTS = [f"064_{n}_IW1" for n in range(135973, 135978)] + [f"064_{n}_IW2" for n in range(135972, 135977)]
PAIRS = [(i, i + 1) for i in range(8)] + [(0, 2), (3, 5), (0, 3), (0, 4)]
PROJECT = "BU64_2025"
LOOKS = "5x1"
JOBS_FILE = "task3_jobs.json"
AOI = "POLYGON((65.0 68.9, 70.6 68.9, 70.6 70.7, 65.0 70.7, 65.0 68.9))"


def plan():
    import asf_search as asf
    scenes = {}
    for d in DATES:
        t0 = dt.date.fromisoformat(d)
        res = asf.search(platform=asf.PLATFORM.SENTINEL1, processingLevel="BURST", beamMode="IW",
                         polarization="VV", relativeOrbit=TRACK, intersectsWith=AOI,
                         start=f"{t0}T00:00:00Z", end=f"{t0 + dt.timedelta(days=1)}T00:00:00Z")
        found = {r.properties["burst"]["fullBurstID"]: r.properties["sceneName"] for r in res
                 if r.properties["burst"]["fullBurstID"] in BURSTS}
        missing = [b for b in BURSTS if b not in found]
        print(d, f"{len(found)}/{len(BURSTS)} bursts", "MISSING: " + ", ".join(missing) if missing else "ok")
        scenes[d] = found
    jobs, table = [], []
    for i, j in PAIRS:
        r, s = DATES[i], DATES[j]
        ids = [b for b in BURSTS if b in scenes[r] and b in scenes[s]]
        jobs.append({"job_type": "INSAR_ISCE_MULTI_BURST", "name": PROJECT,
                     "job_parameters": {"reference": [scenes[r][b] for b in ids],
                                        "secondary": [scenes[s][b] for b in ids],
                                        "apply_water_mask": True, "looks": LOOKS}})
        days = (dt.date.fromisoformat(s) - dt.date.fromisoformat(r)).days
        table.append(f"{r} -> {s}  {days:>3} d  {len(ids)} bursts")
    json.dump(jobs, open(JOBS_FILE, "w"), indent=1)
    print("\n".join(table))
    print(f"\n{len(jobs)} jobs written to {JOBS_FILE}. Nothing submitted.")


def login():
    from hyp3_sdk import HyP3
    user = input("Earthdata username: ").strip()
    pw = getpass.getpass("Earthdata password (hidden): ")
    return HyP3(username=user, password=pw)


def submit():
    jobs = json.load(open(JOBS_FILE))
    h = login()
    print("Credits available before:", h.check_credits())
    if input(f"Submit {len(jobs)} jobs to HyP3? Type YES: ").strip() != "YES":
        sys.exit("Cancelled - nothing submitted.")
    try:
        batch = h.submit_prepared_jobs(jobs)
    except Exception as e:
        sys.exit(f"HyP3 rejected the submission:\n{e}")
    with open("task3_job_ids.txt", "w") as f:
        for job in batch:
            f.write(f"{job.job_id}\n")
    print(f"Submitted {len(batch)} jobs (project '{PROJECT}'). IDs saved to task3_job_ids.txt")
    print("Credits remaining:", h.check_credits())


def status():
    h = login()
    batch = h.find_jobs(name=PROJECT)
    counts = {}
    for job in batch:
        counts[job.status_code] = counts.get(job.status_code, 0) + 1
    print(counts)
    for job in batch:
        if job.status_code == "FAILED":
            print("FAILED:", job.job_id, getattr(job, "logs", ""))


def download(folder):
    from hyp3_sdk import Batch
    h = login()
    batch = h.find_jobs(name=PROJECT)
    done = Batch([j for j in batch if j.succeeded()])
    print(f"{len(done)} of {len(batch)} jobs succeeded; downloading to {folder}")
    done.download_files(folder)
    print("Done. Products expire 14 days after processing.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    if cmd == "plan": plan()
    elif cmd == "submit": submit()
    elif cmd == "status": status()
    elif cmd == "download": download(sys.argv[2])
    else: sys.exit("Use: plan | submit | status | download <folder>")
