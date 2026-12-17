"""
Companion to cluster_isosteric_motifs.py / export_motif_clusters_datawarrior.py:
those two only ever keep aggregate counts per cluster (instance_count,
distinct_pair_count) -- the actual per-pair/per-instance membership
(c["pair_ids"] in cluster_isosteric_motifs.py) is computed in memory and then
thrown away before anything is written to disk. This script reruns the exact
same clustering pass (same assignments JSON + fingerprint pickle, same
consistent-SMARTS/multiplicity cluster key, same rank order) but keeps every
instance's (ref_pdb, hit_pdb, mimic, score, instance SMILES) tuple, and writes
one row-per-instance .dwar file per cluster into its own output folder --
so opening any single cluster's file in DataWarrior shows its full membership,
not just the one baked-in example the summary file has.

Clusters with only 1 instance are skipped (not interesting to browse
individually); by default this stops after the last cluster with
instance_count > 1 in the existing ranking (rank 131 for the
3D_no_..._ionized7.4 run).

Usage: python export_motif_cluster_details_datawarrior.py [--run-id ID] [--min-score S] [--out-dir DIR]
"""
import argparse
import csv
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROLIF_V2_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))  # one level deeper now: scripts/datawarrior_exports/
PROJECT_ROOT = os.path.dirname(PROLIF_V2_ROOT)
RESULTS_DIR = os.path.join(PROLIF_V2_ROOT, "results")
DISCOVERY_DIR = os.path.join(PROJECT_ROOT, "results", "motif_analysis")

sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))  # ProLIF_v2/scripts/, for modules that stayed there
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "plip_isostere"))

import run_prolif as rp  # noqa: E402,F401
import common as plip_common  # noqa: E402
from utils import fmt_eta  # noqa: E402
from export_prolif_datawarrior import matched_hit_atom_indices, build_hit_ligand_mol  # noqa: E402
from summarize_ifg_groups import smiles_to_consistent_smarts  # noqa: E402
from ifg import identify_functional_groups  # noqa: E402
from generate_highlighted_pngs import atom_color_cell  # noqa: E402
from smiles_to_idcode import IdcodeConverter  # noqa: E402

from rdkit import Chem  # noqa: E402

RUN_ID_DEFAULT = "3D_no_2.7_0.25_Xray_16_0.5_0.8_7.5_0.95_0.8_ionized7.4"

# Same convention as export_discovery_datawarrior.py: SMILES is the FULL hit
# ligand (not just the isolated matched fragment), with orange = ProLIF-matched
# atoms and magenta = same-functional-group completion atoms, painted via
# DataWarrior's atomColorInfo mechanism -- but scoped to just THIS row's one
# functional-group instance (fg.atomIds), not the pair's whole matched
# footprint, since a single pair can contribute instances to several clusters.
ATOM_COLOR_COLUMN = "SMILES_Highlight"
ATOM_COLOR_PARENT = "SMILES"

DETAIL_HEADER = [
    "SMILES", ATOM_COLOR_COLUMN, "Ref_PDB", "Ref_Lig", "Ref_Num", "Hit_PDB", "Mimic", "Mimic_Num",
    "Score", "Ref_Site_ID", "Hit_Site_ID",
]


def _site_row(pdb, chain, lig, num, site_id):
    return {"site_id": site_id, "pdb_id": pdb, "chain": chain, "lig_resnum": num, "lig_resname": lig}


def write_dwar(out_path, header, data_rows, idcode_columns,
                atom_color_column=None, atom_color_parent=None):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write("<datawarrior-fileinfo>\r\n")
        f.write('<version="3.2">\r\n')
        f.write(f'<created="{int(time.time() * 1000)}">\r\n')
        f.write(f'<rowcount="{len(data_rows)}">\r\n')
        f.write("</datawarrior-fileinfo>\r\n")
        f.write("<column properties>\r\n")
        for name in idcode_columns:
            f.write(f'<columnName="{name}">\r\n')
            f.write('<columnProperty="specialType\tidcode">\r\n')
        if atom_color_column:
            f.write(f'<columnName="{atom_color_column}">\r\n')
            f.write('<columnProperty="specialType\tatomColorInfo">\r\n')
            f.write(f'<columnProperty="parent\t{atom_color_parent}">\r\n')
        f.write("</column properties>\r\n")
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(data_rows)


def safe_slug(text, max_len=20):
    keep = "".join(c if (c.isalnum() or c in "-_") else "_" for c in text)
    return keep[:max_len].strip("_") or "x"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--tmalign", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--min-instances", type=int, default=2,
                         help="skip clusters with fewer than this many instances (default 2, i.e. skip singletons)")
    args = parser.parse_args()

    tm_path = args.tmalign
    if tm_path is None:
        base_tm_run_id = args.run_id.replace("_ionized7.4", "")
        results_dir = os.path.join(PROJECT_ROOT, "results")
        clean = os.path.join(results_dir, f"tmalign_results_{base_tm_run_id}_clean.json")
        plain = os.path.join(results_dir, f"tmalign_results_{base_tm_run_id}.json")
        tm_path = clean if os.path.exists(clean) else plain
    plip_common.set_tmalign_json(tm_path)

    discovery_json = os.path.join(DISCOVERY_DIR, f"prolif_discovery_results_{args.run_id}.json")
    fp_pickle = os.path.join(DISCOVERY_DIR, f"prolif_fingerprint_from_discovery_{args.run_id}.pkl")
    out_dir = args.out_dir or os.path.join(RESULTS_DIR, f"isosteric_motif_clusters_{args.run_id}_by_cluster")
    os.makedirs(out_dir, exist_ok=True)

    import json
    with open(discovery_json, encoding="utf-8") as f:
        assignments = json.load(f)
    assignments = [a for a in assignments if a.get("prolif_plif_score") is not None
                   and float(a["prolif_plif_score"]) >= args.min_score]
    print(f"Loaded {len(assignments)} assignments (min_score={args.min_score})")

    import prolif as plf
    fp = plf.Fingerprint.from_pickle(fp_pickle)
    ifp_by_site = dict(zip(fp.site_ids, fp.ifp.values()))

    idcode = IdcodeConverter()
    ref_group_cache = {}
    hit_mol_cache = {}
    hit_smiles_cache = {}  # hit_sid -> (full_smiles, full_smiles_idcode)
    # (consistent_smarts, multiplicity) -> {"count": int, "rows": [detail rows]}
    clusters = {}
    smarts_cache = {}
    n_ok = n_fail = n_instances = n_highlight = 0
    t0 = time.time()
    total = len(assignments)

    for i, a in enumerate(assignments, 1):
        ref_sid = f"ref_{a['ref']}_{a['ref_lig']}_{a['ref_num']}"
        hit_sid = f"hit_{a['hit']}_{a['mimic']}_{a['mimic_num']}"
        ref_row = _site_row(a["ref"], a["ref_chain"], a["ref_lig"], a["ref_num"], ref_sid)
        hit_row = _site_row(a["hit"], a["mimic_chain"], a["mimic"], a["mimic_num"], hit_sid)

        hit_ifp = ifp_by_site.get(hit_sid)
        if hit_ifp is None:
            n_fail += 1
            continue
        try:
            red_idxs, score, err = matched_hit_atom_indices(
                ref_row, hit_row, hit_ifp, fp, ref_group_cache, forced_p_idx=a["ref_p_idx"])
            if err or not red_idxs:
                n_fail += 1
                continue

            if hit_sid not in hit_mol_cache:
                hit_mol_cache[hit_sid] = build_hit_ligand_mol(hit_row)
            lig_mol, mol_err = hit_mol_cache[hit_sid]
            if lig_mol is None:
                n_fail += 1
                continue

            # Isolated from the rest of the pair's processing: a molecule that
            # can't be RemoveHs/MolToSmiles'd as a whole (some organometallic
            # hits raise here) should only cost this ONE pair its full-ligand
            # picture, not silently drop it (and every functional-group
            # instance/cluster it contributes) the way an uncaught exception
            # in the outer try would -- that previously shrank 272 clusters /
            # 1831 instances down to 268 / 1813 vs. the summary .dwar's own
            # counts, breaking the Rank <-> cluster_NNN file correspondence.
            if hit_sid not in hit_smiles_cache:
                try:
                    full_smiles = Chem.MolToSmiles(Chem.RemoveHs(lig_mol), canonical=True)
                    hit_smiles_cache[hit_sid] = (full_smiles, idcode.smiles_to_idcode(full_smiles))
                except Exception:
                    hit_smiles_cache[hit_sid] = (None, "")
            full_smiles, full_smiles_idcode = hit_smiles_cache[hit_sid]

            fgs = identify_functional_groups(lig_mol)
            matched_fgs = [fg for fg in fgs if set(fg.atomIds) & red_idxs]
            if not matched_fgs:
                n_fail += 1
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
                c = clusters.setdefault(key, {"count": 0, "rows": []})
                for fg in same_group_fgs:
                    n_instances += 1
                    c["count"] += 1
                    fg_atoms = set(fg.atomIds)
                    orange_idxs = fg_atoms & red_idxs
                    purple_idxs = fg_atoms - red_idxs
                    if full_smiles is None:
                        # Whole-ligand SMILES unavailable for this hit -- fall
                        # back to the isolated fragment so the row/cluster is
                        # still kept (see note above the hit_smiles_cache block).
                        row_smiles_idcode = idcode.smiles_to_idcode(fg.type)
                        highlight = ""
                    else:
                        row_smiles_idcode = full_smiles_idcode
                        highlight = atom_color_cell(lig_mol, full_smiles, orange_idxs, purple_idxs, idcode)
                        if highlight is None:
                            highlight = ""
                    n_highlight += bool(highlight)
                    c["rows"].append([
                        row_smiles_idcode, highlight, a["ref"], a["ref_lig"], a["ref_num"],
                        a["hit"], a["mimic"], a["mimic_num"],
                        round(a["prolif_plif_score"], 3), ref_sid, hit_sid,
                    ])

            n_ok += 1
        except Exception:
            n_fail += 1
            continue

        if i % 200 == 0 or i == total:
            eta = (time.time() - t0) / i * (total - i)
            print(f"  [{i}/{total}] ok={n_ok} fail={n_fail} clusters_so_far={len(clusters)} (ETA {fmt_eta(eta)})")

    print(f"\n{n_ok}/{total} pairs contributed >=1 functional-group instance ({n_fail} skipped/failed)")
    print(f"{n_instances} total instances -> {len(clusters)} distinct consistent-SMARTS clusters")
    print(f"{n_highlight}/{n_instances} instances got inline atom-color highlighting")

    ranked = sorted(clusters.items(), key=lambda kv: kv[1]["count"], reverse=True)

    n_written = n_skipped = 0
    for rank, ((smarts, multiplicity), c) in enumerate(ranked, 1):
        if c["count"] < args.min_instances:
            n_skipped += 1
            continue
        example_mimic = c["rows"][0][6]
        fname = f"cluster_{rank:03d}_mult{multiplicity}_{safe_slug(example_mimic)}.dwar"
        out_path = os.path.join(out_dir, fname)

        write_dwar(out_path, DETAIL_HEADER, c["rows"], idcode_columns={"SMILES"},
                   atom_color_column=ATOM_COLOR_COLUMN, atom_color_parent=ATOM_COLOR_PARENT)
        n_written += 1

    print(f"Wrote {n_written} per-cluster .dwar files to {out_dir} "
          f"({n_skipped} clusters skipped for having <{args.min_instances} instances)")
    print(f"idcode conversion failures: {idcode.n_failed}")


if __name__ == "__main__":
    main()
