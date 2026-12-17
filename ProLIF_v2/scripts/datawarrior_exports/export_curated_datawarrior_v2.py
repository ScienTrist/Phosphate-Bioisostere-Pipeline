"""
DataWarrior export of the CURATED dataset, filtered by the expert-calibrated
logistic model fit in the separate pair-review app (not part of this repo)
instead of the old flat PLIF_no_VdW >= min(1, 2/ref_bits) rule. The model was
fit on all unambiguous two-reviewer consensus ratings (120 pairs) using five
covariates:
PLIF_no_VdW, PLIF_with_VdW, ref_bits_novdw, pocket_rmsd, and the minimum
heavy-atom distance between the reference phosphate and the hit's isosteric
atoms (isostere_pocket_crosstab/compute_phosphate_hit_distance.py). Cross-
validated AUC = 0.956 vs 0.770 balanced accuracy for the old rule on the same
labeled set -- see ProLIF_v2/expert_filter_model_v2.json for the
persisted coefficients/threshold.

Structural clustering is the 60%-similarity Butina clustering
(isostere_pocket_crosstab/cluster_smarts_structural.py --cutoff 0.4) --
deliberately NOT the looser 30% one, since 60% is what kept pocket-type
specificity signal legible without washing it into one generic supercluster
(see that earlier comparison).

Reuses export_discovery_datawarrior.py's/export_prolif_datawarrior.py's own
structure-building and atom-highlighting machinery unchanged. Filtering
happens BEFORE the expensive per-row rendering step, not after, so this only
pays the structure-building cost for rows that actually survive.

Usage: python export_curated_datawarrior_v2.py [--run-id ID] [--out path]
"""
import argparse
import json
import os
import sqlite3
import sys
import time
import warnings

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROLIF_V2_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))  # one level deeper now: scripts/datawarrior_exports/
PROJECT_ROOT = os.path.dirname(PROLIF_V2_ROOT)
RESULTS_DIR = os.path.join(PROLIF_V2_ROOT, "results")
DISCOVERY_DIR = os.path.join(PROJECT_ROOT, "results", "motif_analysis")
CROSSTAB_DIR = os.path.join(PROJECT_ROOT, "isostere_pocket_crosstab")
POCKET_TYPES_RESULTS = os.path.join(PROJECT_ROOT, "pocket_types", "results")
# review.db is produced by the separate pair-review app, which is not part of
# this repo -- point this at your own copy to re-run the curated export.
REVIEW_DB = os.path.join(PROLIF_V2_ROOT, "review_app", "data", "review.db")

sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))  # ProLIF_v2/scripts/, for modules that stayed there
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "plip_isostere"))

import run_prolif as rp  # noqa: E402
import common as plip_common  # noqa: E402
from utils import fmt_eta  # noqa: E402
from export_to_datawarrior import CRYSTALLOGRAPHIC_SOLVENTS  # noqa: E402
from export_prolif_datawarrior import matched_hit_atom_indices, build_hit_ligand_mol  # noqa: E402
from export_discovery_datawarrior import (  # noqa: E402
    build_better_hit_ligand_mol, remap_atom_indices_by_name, write_dwar,
    _site_row, ATOM_COLOR_COLUMN,
)
from export_prolif_datawarrior import expand_to_functional_groups, atom_names  # noqa: E402
from generate_highlighted_pngs import atom_color_cell  # noqa: E402
from smiles_to_idcode import IdcodeConverter  # noqa: E402
from summarize_ifg_groups import smiles_to_consistent_smarts  # noqa: E402
from ifg import identify_functional_groups  # noqa: E402

from rdkit import Chem  # noqa: E402

RUN_ID_DEFAULT = "3D_no_2.7_0.25_Xray_16_0.5_0.8_7.5_0.95_0.8"
MODEL_JSON = os.path.join(PROLIF_V2_ROOT, "expert_filter_model_v2.json")
DIST_CSV_DEFAULT = os.path.join(
    PROJECT_ROOT, "isostere_pocket_crosstab",
    f"phosphate_hit_min_dist_{RUN_ID_DEFAULT}.csv")

HEADER = [
    "SMILES", ATOM_COLOR_COLUMN, "Pocket_Type", "Mimic", "Ref_PDB", "Hit_PDB",
    "Ref_Site", "Hit_Site",
    "PLIF_no_VdW", "PLIF_with_VdW", "Ref_N_Bits_NoVdW", "Pocket_RMSD",
    "Min_Phosphate_Hit_Dist", "Model_Probability",
    "Cluster_ID", "Cluster_Label", "Isosteric_Atom_Names", "Isosteric_Fraction",
    "Crystallographic_Solvent",
]


def load_model(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def model_probability(model, feature_values):
    logit = model["intercept"] + sum(
        model["coefficients"][k] * feature_values[k] for k in model["features"])
    return 1.0 / (1.0 + pow(2.718281828459045, -logit))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    parser.add_argument("--tmalign", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dist-csv", default=None)
    args = parser.parse_args()

    tm_path = args.tmalign
    if tm_path is None:
        results_dir = os.path.join(PROJECT_ROOT, "results")
        clean = os.path.join(results_dir, f"tmalign_results_{args.run_id}_clean.json")
        plain = os.path.join(results_dir, f"tmalign_results_{args.run_id}.json")
        tm_path = clean if os.path.exists(clean) else plain
    plip_common.set_tmalign_json(tm_path)

    discovery_json = os.path.join(DISCOVERY_DIR, f"prolif_discovery_results_{args.run_id}.json")
    fp_pickle = os.path.join(DISCOVERY_DIR, f"prolif_fingerprint_from_discovery_{args.run_id}.pkl")
    cluster_json_path = os.path.join(CROSSTAB_DIR, "smarts_cluster_assignments.json")
    out_path = args.out or os.path.join(RESULTS_DIR, f"discovery_curated_v2_{args.run_id}.dwar")
    dist_csv_path = args.dist_csv or DIST_CSV_DEFAULT

    model = load_model(MODEL_JSON)
    print(f"Loaded expert filter model v2 (CV AUC={model['cv_auc_mean']:.3f}, "
          f"threshold p>={model['threshold']:.3f}, n_labeled={model['n_labeled']})")

    with open(discovery_json, encoding="utf-8") as f:
        assignments = json.load(f)
    print(f"Loaded {len(assignments)} assignments (pre-filter)")

    conn = sqlite3.connect(REVIEW_DB)
    cur = conn.cursor()
    cur.execute("SELECT pair_id, prolif_plif_score_with_vdw, ref_n_bits_novdw, pocket_rmsd FROM pairs")
    pool_metrics = {pid: (vdw, bits, rmsd) for pid, vdw, bits, rmsd in cur.fetchall()}
    conn.close()
    print(f"Loaded {len(pool_metrics)} pair metrics from review pool")

    dist_by_pair = {}
    with open(dist_csv_path, newline="", encoding="utf-8") as f:
        import csv as _csv2
        for row in _csv2.DictReader(f):
            dist_by_pair[row["pair_id"]] = float(row["min_phosphate_hit_dist"])
    print(f"Loaded {len(dist_by_pair)} phosphate-to-hit distances")

    smarts_to_cluster, cluster_info = {}, {}
    with open(cluster_json_path, encoding="utf-8") as f:
        for c in json.load(f):
            cluster_info[c["cluster_id"]] = c
            for s in c["member_smarts"]:
                smarts_to_cluster[s] = c["cluster_id"]
    print(f"Loaded {len(cluster_info)} structural clusters (60% similarity) covering {len(smarts_to_cluster)} SMARTS types")

    pocket_labels = {}
    import csv as _csv
    with open(os.path.join(POCKET_TYPES_RESULTS, "aa_type_categories.csv"), newline="") as f:
        for row in _csv.DictReader(f):
            pocket_labels[row["site_id"]] = row["category"]

    # ---- apply the model-based curation filter BEFORE any expensive rendering ----
    n_no_pool_match = 0
    n_no_dist_match = 0
    curated = []
    for a in assignments:
        ref_sid = f"ref_{a['ref']}_{a['ref_lig']}_{a['ref_num']}"
        hit_sid = f"hit_{a['hit']}_{a['mimic']}_{a['mimic_num']}"
        pair_id = f"{ref_sid}__{hit_sid}"
        m = pool_metrics.get(pair_id)
        if m is None or m[1] is None:
            n_no_pool_match += 1
            continue
        dist = dist_by_pair.get(pair_id)
        if dist is None:
            n_no_dist_match += 1
            continue
        score_vdw, ref_bits, rmsd = m
        ref_bits = int(ref_bits)
        prob = model_probability(model, {
            "plif_no_vdw": a["prolif_plif_score"], "plif_with_vdw": score_vdw,
            "ref_bits": ref_bits, "pocket_rmsd": rmsd, "min_phosphate_hit_dist": dist,
        })
        if prob >= model["threshold"]:
            curated.append((a, ref_sid, hit_sid, score_vdw, ref_bits, rmsd, dist, prob))

    print(f"Curation filter (expert model v2, p >= {model['threshold']:.3f}): "
          f"{len(curated)}/{len(assignments)} survive "
          f"({n_no_pool_match} no pool metric match, {n_no_dist_match} no distance match, excluded)")

    import prolif as plf
    fp = plf.Fingerprint.from_pickle(fp_pickle)
    ifp_by_site = dict(zip(fp.site_ids, fp.ifp.values()))

    idcode = IdcodeConverter()
    ref_group_cache, hit_mol_cache, better_mol_cache, smarts_cache = {}, {}, {}, {}
    data_rows = []
    n_ok = n_fail = 0
    t0 = time.time()
    total = len(curated)

    for i, (a, ref_sid, hit_sid, score_vdw, ref_bits, rmsd, dist, prob) in enumerate(curated, 1):
        ref_row = _site_row(a["ref"], a["ref_chain"], a["ref_lig"], a["ref_num"], ref_sid)
        hit_row = _site_row(a["hit"], a["mimic_chain"], a["mimic"], a["mimic_num"], hit_sid)

        elapsed = time.time() - t0
        eta = elapsed / i * (total - i) if i else 0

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

            if hit_sid not in better_mol_cache:
                better_mol_cache[hit_sid] = build_better_hit_ligand_mol(hit_row)
            better_mol, better_err = better_mol_cache[hit_sid]
            display_mol, display_idxs = lig_mol, red_idxs
            if better_mol is not None:
                mapped_idxs, ok = remap_atom_indices_by_name(red_idxs, lig_mol, better_mol)
                if ok:
                    display_mol, display_idxs = better_mol, mapped_idxs

            expanded_idxs = expand_to_functional_groups(display_mol, display_idxs)
            purple_idxs = expanded_idxs - display_idxs
            full_smiles = Chem.MolToSmiles(Chem.RemoveHs(display_mol), canonical=True)
            total_heavy = sum(1 for at in display_mol.GetAtoms() if at.GetAtomicNum() > 1)
            iso_heavy = sum(1 for idx in expanded_idxs if display_mol.GetAtomWithIdx(idx).GetAtomicNum() > 1)
            fraction = iso_heavy / total_heavy if total_heavy else 0.0
            names = atom_names(display_mol, display_idxs)

            smiles_idcode = idcode.smiles_to_idcode(full_smiles)
            if not smiles_idcode:
                full_smiles = Chem.MolToSmiles(Chem.RemoveHs(display_mol), canonical=True, isomericSmiles=False)
                smiles_idcode = idcode.smiles_to_idcode(full_smiles)
            highlight = atom_color_cell(display_mol, full_smiles, display_idxs, purple_idxs, idcode) or ""

            mimic = a["mimic"]
            is_solvent = mimic in CRYSTALLOGRAPHIC_SOLVENTS
            consistent_smarts, cluster_id, cluster_label = "", -1, "Crystallographic solvent/buffer (not clustered)"
            if not is_solvent:
                fgs = identify_functional_groups(display_mol)
                matched_fgs = [fg for fg in fgs if set(fg.atomIds) & display_idxs]
                best_fg = max(matched_fgs, key=lambda fg: len(set(fg.atomIds) & display_idxs), default=None)
                if best_fg is not None:
                    consistent_smarts = smiles_to_consistent_smarts(best_fg.type, smarts_cache) or ""
                cid = smarts_to_cluster.get(consistent_smarts)
                if cid is not None:
                    c = cluster_info[cid]
                    cluster_id = cid
                    cluster_label = c["representative_smiles"] + (f" (+{c['size']-1} variants)" if c["size"] > 1 else "")
                else:
                    cluster_id, cluster_label = -2, "No functional-group / cluster match"

            pocket_type = pocket_labels.get(ref_sid, "")

        except Exception:
            n_fail += 1
            continue

        n_ok += 1
        if n_ok % 100 == 0 or n_ok == total:
            print(f"  [{i}/{total}] ok={n_ok} fail={n_fail} (ETA {fmt_eta(eta)})")

        data_rows.append([
            smiles_idcode, highlight, pocket_type, mimic, a["ref"], a["hit"], ref_sid, hit_sid,
            round(a["prolif_plif_score"], 3), round(score_vdw, 3), ref_bits,
            round(rmsd, 3), round(dist, 3), round(prob, 3),
            cluster_id, cluster_label, ", ".join(names), round(fraction, 3),
            "Yes" if is_solvent else "No",
        ])

    write_dwar(out_path, HEADER, data_rows)
    print(f"\n{n_ok}/{total} curated pairs rendered, {n_fail} failed.")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
