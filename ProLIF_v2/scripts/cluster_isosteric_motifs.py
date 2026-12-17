"""
Clusters the isosteric functional groups found across a discover_candidates.py
run's winning assignments -- the discovery-run equivalent of
summarize_ifg_groups.py's clustering, but computed fresh from
prolif_discovery_results_{run_id}.json + its fingerprint pickle instead of
reading pre-computed ifg_group_type_smiles columns from the old, deprecated
build_ifg_prolif_dataset.py CSV chain.

For each winning (ref, hit) assignment: rebuild the hit ligand mol, recover
which atoms ProLIF actually matched (matched_hit_atom_indices, forced_p_idx
from the assignment's own greedy decision -- same convention export_discovery_
datawarrior.py uses), then run ifg.py's identify_functional_groups() on the
whole ligand and keep every functional group that overlaps the matched atoms
at all. Each such group is one "instance" (same counting convention
summarize_ifg_groups.py uses: a row with 2 independently-matched groups, e.g.
a malonate's two carboxylates, contributes 2 instances).

Groups are then clustered by CONSISTENT SMARTS (summarize_ifg_groups.
smiles_to_consistent_smarts, reused directly -- a plain per-instance SMARTS
isn't canonical, so this is what actually makes "same functional group,
different source ligand" collapse into one bucket) rather than raw SMILES
text.

Within that, the cluster key is (consistent_smarts, multiplicity), where
multiplicity is how many instances of that SAME group got matched together
in a single pair (e.g. malonate's two carboxylates, citrate's three) -- so a
mono-acid, a di-acid and a tri-acid never share a bucket even though they'd
reduce to the same bare SMARTS. This is general, not carboxylate-specific: any
motif that happens to co-occur multiple times within one matched ligand splits
the same way; anything that never co-occurs multiply just gets a single
multiplicity=1 bucket, unchanged from before.

Output: a JSON file with one entry per cluster (consistent SMARTS, instance
count, distinct-pair count, a representative example SMILES + a base64 PNG
rendering of it, and one concrete (ref_pdb, hit_pdb, mimic) example) --
consumed by the HTML artifact that visualizes this.

Usage: python cluster_isosteric_motifs.py [--run-id ID] [--min-score S] [--out path]
"""
import argparse
import base64
import io
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROLIF_V2_ROOT = os.path.dirname(SCRIPT_DIR)
PROJECT_ROOT = os.path.dirname(PROLIF_V2_ROOT)
RESULTS_DIR = os.path.join(PROLIF_V2_ROOT, "results")
DISCOVERY_DIR = os.path.join(PROJECT_ROOT, "results", "motif_analysis")

sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "plip_isostere"))

import run_prolif as rp  # noqa: E402
import phosphate_ifp as pif  # noqa: E402
import common as plip_common  # noqa: E402
from utils import fmt_eta, write_failure_log  # noqa: E402
from export_prolif_datawarrior import matched_hit_atom_indices, build_hit_ligand_mol  # noqa: E402
from summarize_ifg_groups import smiles_to_consistent_smarts  # noqa: E402
from ifg import identify_functional_groups  # noqa: E402

from rdkit import Chem  # noqa: E402
from rdkit.Chem.Draw import rdMolDraw2D  # noqa: E402

RUN_ID_DEFAULT = "3D_no_2.7_0.25_Xray_16_0.5_0.8_7.5_0.95_0.8_ionized7.4"


def _site_row(pdb, chain, lig, num, site_id):
    return {"site_id": site_id, "pdb_id": pdb, "chain": chain, "lig_resnum": num, "lig_resname": lig}


def render_png_b64(smiles, size=220):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    drawer = rdMolDraw2D.MolDraw2DCairo(size, size)
    drawer.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    png_bytes = drawer.GetDrawingText()
    return base64.b64encode(png_bytes).decode("ascii")


def run_clustering(run_id, min_score=0.0, tmalign_json_path=None, out_path=None):
    """Callable entry point (used by main_prolif.py's Step 8, and by main()
    below for standalone CLI use) -- everything main() used to do inline,
    factored out so an already-known tmalign_json_path (e.g. one
    run_prolif_discovery already resolved this same run) doesn't need
    re-resolving here."""
    tm_path = tmalign_json_path
    if tm_path is None:
        base_tm_run_id = run_id.replace("_ionized7.4", "")
        results_dir = os.path.join(PROJECT_ROOT, "results")
        clean = os.path.join(results_dir, f"tmalign_results_{base_tm_run_id}_clean.json")
        plain = os.path.join(results_dir, f"tmalign_results_{base_tm_run_id}.json")
        tm_path = clean if os.path.exists(clean) else plain
    plip_common.set_tmalign_json(tm_path)

    discovery_json = os.path.join(DISCOVERY_DIR, f"prolif_discovery_results_{run_id}.json")
    fp_pickle = os.path.join(DISCOVERY_DIR, f"prolif_fingerprint_from_discovery_{run_id}.pkl")
    out_path = out_path or os.path.join(RESULTS_DIR, f"isosteric_motif_clusters_{run_id}.json")

    with open(discovery_json, encoding="utf-8") as f:
        assignments = json.load(f)
    assignments = [a for a in assignments if a.get("prolif_plif_score") is not None
                   and float(a["prolif_plif_score"]) >= min_score]
    print(f"Loaded {len(assignments)} assignments (min_score={min_score})")

    import prolif as plf
    fp = plf.Fingerprint.from_pickle(fp_pickle)
    ifp_by_site = dict(zip(fp.site_ids, fp.ifp.values()))

    ref_group_cache = {}
    hit_mol_cache = {}
    # (consistent_smarts, multiplicity) -> {"count": int, "pair_ids": set, "type_smiles_counts": {smiles: n}, "example": (ref,hit,mimic)}
    clusters = {}
    smarts_cache = {}
    n_ok = n_fail = n_instances = 0
    t0 = time.time()
    total = len(assignments)

    failures_log_path = os.path.join(DISCOVERY_DIR, f"ifg_clustering_failures_{run_id}.log")
    all_failures = []

    def _fail(pair_id, phase, reason):
        nonlocal n_fail
        n_fail += 1
        all_failures.append({"phase": phase, "site": pair_id, "reason": reason})

    for i, a in enumerate(assignments, 1):
        ref_sid = f"ref_{a['ref']}_{a['ref_lig']}_{a['ref_num']}"
        hit_sid = f"hit_{a['hit']}_{a['mimic']}_{a['mimic_num']}"
        pair_id = f"{ref_sid} vs {hit_sid}"
        ref_row = _site_row(a["ref"], a["ref_chain"], a["ref_lig"], a["ref_num"], ref_sid)
        hit_row = _site_row(a["hit"], a["mimic_chain"], a["mimic"], a["mimic_num"], hit_sid)

        hit_ifp = ifp_by_site.get(hit_sid)
        if hit_ifp is None:
            _fail(pair_id, "no_hit_fingerprint", f"{hit_sid} not in fingerprint pickle {os.path.basename(fp_pickle)}")
            continue
        try:
            red_idxs, score, err = matched_hit_atom_indices(
                ref_row, hit_row, hit_ifp, fp, ref_group_cache, forced_p_idx=a["ref_p_idx"])
            if err or not red_idxs:
                _fail(pair_id, "no_matched_atoms", err or "matched_hit_atom_indices returned no atoms")
                continue

            if hit_sid not in hit_mol_cache:
                hit_mol_cache[hit_sid] = build_hit_ligand_mol(hit_row)
            lig_mol, mol_err = hit_mol_cache[hit_sid]
            if lig_mol is None:
                _fail(pair_id, "ligand_mol_build_failed", mol_err or "build_hit_ligand_mol returned None")
                continue

            fgs = identify_functional_groups(lig_mol)
            matched_fgs = [fg for fg in fgs if set(fg.atomIds) & red_idxs]
            if not matched_fgs:
                _fail(pair_id, "no_functional_group_overlap",
                      f"{len(fgs)} functional groups found on ligand, none overlap the matched atoms")
                continue

            fgs_by_smarts = {}
            for fg in matched_fgs:
                smarts = smiles_to_consistent_smarts(fg.type, smarts_cache)
                if smarts is None:
                    continue
                fgs_by_smarts.setdefault(smarts, []).append(fg)

            for smarts, same_group_fgs in fgs_by_smarts.items():
                multiplicity = len(same_group_fgs)
                key = (smarts, multiplicity)
                c = clusters.setdefault(key, {"count": 0, "pair_ids": set(),
                                               "type_smiles_counts": {}, "example": None})
                for fg in same_group_fgs:
                    n_instances += 1
                    c["count"] += 1
                    c["type_smiles_counts"][fg.type] = c["type_smiles_counts"].get(fg.type, 0) + 1
                c["pair_ids"].add((ref_sid, hit_sid))
                if c["example"] is None:
                    c["example"] = (a["ref"], a["hit"], a["mimic"], round(a["prolif_plif_score"], 3))

            n_ok += 1
        except Exception as e:
            _fail(pair_id, "unhandled_exception", f"{type(e).__name__}: {e}")
            continue

        if i % 200 == 0 or i == total:
            eta = (time.time() - t0) / i * (total - i)
            print(f"  [{i}/{total}] ok={n_ok} fail={n_fail} clusters_so_far={len(clusters)} (ETA {fmt_eta(eta)})")
            if all_failures:
                write_failure_log(failures_log_path, run_id, all_failures, step_label="Step 8 IFG clustering")

    print(f"\n{n_ok}/{total} pairs contributed >=1 functional-group instance ({n_fail} skipped/failed)")
    print(f"{n_instances} total instances -> {len(clusters)} distinct consistent-SMARTS clusters")
    if all_failures:
        write_failure_log(failures_log_path, run_id, all_failures, step_label="Step 8 IFG clustering")
        print(f"{len(all_failures)} total failures logged -> {failures_log_path}")

    ranked = sorted(clusters.items(), key=lambda kv: kv[1]["count"], reverse=True)

    out_clusters = []
    n_clusters_total = len(ranked)
    print(f"Rendering representative structures ({n_clusters_total} clusters)...")
    t_render0 = time.time()
    for rank, ((smarts, multiplicity), c) in enumerate(ranked, 1):
        rep_smiles = max(c["type_smiles_counts"].items(), key=lambda kv: kv[1])[0]
        png_b64 = render_png_b64(rep_smiles)
        ref_pdb, hit_pdb, mimic, ex_score = c["example"]
        if rank % 100 == 0 or rank == n_clusters_total:
            eta = (time.time() - t_render0) / rank * (n_clusters_total - rank)
            print(f"  [{rank}/{n_clusters_total}] (ETA {fmt_eta(eta)})")
        out_clusters.append({
            "rank": rank,
            "consistent_smarts": smarts,
            "multiplicity": multiplicity,
            "representative_smiles": rep_smiles,
            "n_smiles_variants": len(c["type_smiles_counts"]),
            "instance_count": c["count"],
            "distinct_pair_count": len(c["pair_ids"]),
            "example_ref_pdb": ref_pdb, "example_hit_pdb": hit_pdb,
            "example_mimic": mimic, "example_score": ex_score,
            "png_b64": png_b64,
        })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "run_id": run_id, "min_score": min_score,
            "total_assignments": total, "n_ok": n_ok, "n_fail": n_fail, "n_instances": n_instances,
            "n_clusters": len(clusters), "clusters": out_clusters,
        }, f, indent=2)
    print(f"Wrote {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--tmalign", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    run_clustering(args.run_id, min_score=args.min_score, tmalign_json_path=args.tmalign, out_path=args.out)


if __name__ == "__main__":
    main()
