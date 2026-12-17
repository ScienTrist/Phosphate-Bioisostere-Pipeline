"""
Produces ProLIF_v2/results/prolif_fingerprint_full_manifest.pkl -- the file
build_pocket_features.py's own default --fp-pickle argument expects.

Running run_prolif.py's own full pipeline against full_manifest.csv (756
reference sites x however many thousands of hit sites) would be a large,
expensive undertaking -- but build_pocket_features.py only ever reads
ifp_by_site for reference sites (_manifest_reference_sites() +
ifp_by_site.get(site_id) inside its main() loop; nothing else in that script
touches a hit site or a scored pair). Pocket-typing is inherently a
reference-site-only property (what does this site's own phosphate group
interact with), so there's no need to fingerprint hits or score any pairs to
unblock it.

This reuses run_prolif.py's own Phase-1-only machinery (_init_worker,
_fingerprint_one_site, run_site_scoped, INTERACTIONS) completely unchanged,
restricted to just the reference-role rows of full_manifest.csv, and skips
Phase 2 (pair scoring) entirely. Writes a real plf.Fingerprint object via
.to_pickle(), in the exact same shape run_prolif.py's own main() would
produce, so build_pocket_features.py's _load_ifp_by_site() (a plain
plf.Fingerprint.from_pickle() + zip(fp.site_ids, fp.ifp.values())) consumes
it identically either way.
"""
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROLIF_V2_ROOT = os.path.join(PROJECT_ROOT, "ProLIF_v2")
SCRIPTS_DIR = os.path.join(PROLIF_V2_ROOT, "scripts")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "isostere_pocket_crosstab", "_combined_ref_manifest.csv")
OUT_PICKLE = os.path.join(PROLIF_V2_ROOT, "results", "prolif_fingerprint_full_manifest.pkl")

sys.path.insert(0, SCRIPTS_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "plip_isostere"))
sys.argv = ["run_prolif.py", MANIFEST_PATH]  # run_prolif.py's own MANIFEST_PATH/RUN_SUFFIX read this at import time


def main():
    import run_prolif as rp

    with open(MANIFEST_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    ref_sites = {r["site_id"]: r for r in rows if r["role"] == "reference"}
    print(f"{len(ref_sites)} unique reference sites in {MANIFEST_PATH}")

    with_pocket = [s for sid, s in ref_sites.items()
                   if os.path.exists(os.path.join(rp.POCKETS_DIR, f"{sid}.pdb"))]
    print(f"{len(with_pocket)}/{len(ref_sites)} have an extracted pocket file "
          f"({len(ref_sites) - len(with_pocket)} missing pockets skipped, same known pre-existing gap "
          f"build_pocket_features.py itself already reports per-site as 'no-prot-mol').")

    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    import prolif as plf

    fp = plf.Fingerprint(rp.INTERACTIONS, parameters={"VdWContact": {"preset": "rdkit"}},
                          use_segid=False, count=True)

    ifp_by_frame, site_id_by_frame = {}, {}
    # Reuse an existing pickle's already-computed sites rather than
    # recomputing the whole (now-larger, combined) set from scratch every
    # time this script's manifest grows -- fingerprinting is deterministic
    # per site_id, so anything already present is trustworthy as-is.
    if os.path.exists(OUT_PICKLE):
        old_fp = plf.Fingerprint.from_pickle(OUT_PICKLE)
        old_ifp_by_site = dict(zip(old_fp.site_ids, old_fp.ifp.values()))
        for site_id, ifp in old_ifp_by_site.items():
            frame = len(ifp_by_frame)
            ifp_by_frame[frame] = ifp
            site_id_by_frame[frame] = site_id
        print(f"Reusing {len(old_ifp_by_site)} already-fingerprinted sites from the existing {OUT_PICKLE}")

    to_compute = [s for s in with_pocket if s["site_id"] not in {v for v in site_id_by_frame.values()}]
    print(f"{len(to_compute)} new sites need fingerprinting")

    n_fail = 0
    total = len(to_compute)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=rp.FINGERPRINT_WORKERS, initializer=rp._init_worker) as pool:
        futures = {pool.submit(rp._fingerprint_one_site, site): site for site in to_compute}
        for i, future in enumerate(as_completed(futures), 1):
            site = futures[future]
            try:
                site_id, ifp, err, groups, dt = future.result()
            except Exception as e:
                site_id, ifp, err = site["site_id"], None, f"{type(e).__name__}: {e}"
            if ifp is None:
                n_fail += 1
                print(f"  [{i}/{total}] {site_id}: FAILED {err}")
                continue
            frame = len(ifp_by_frame)
            ifp_by_frame[frame] = ifp
            site_id_by_frame[frame] = site_id
            if i % 100 == 0 or i == total:
                elapsed = time.time() - t0
                print(f"  [{i}/{total}] ok={i - n_fail} fail={n_fail} ({elapsed:.0f}s elapsed)")

    n_ok = len(ifp_by_frame)
    print(f"\n{n_ok}/{total} reference sites fingerprinted, {n_fail} failed.")
    fp.ifp = ifp_by_frame
    fp.site_ids = [site_id_by_frame[i] for i in range(n_ok)]
    fp.to_pickle(OUT_PICKLE)
    print(f"Wrote {OUT_PICKLE}")


if __name__ == "__main__":
    main()
