"""
Computes, for every pair in review.db's `pairs` table, the minimum heavy-atom
distance between the reference phosphate group's atoms (ref_phosphate_atom_names)
and the hit ligand's already-identified isosteric atoms (red_atom_names -- the
atoms the pipeline matched to the phosphate when building the DataWarrior
atom-highlighting), after putting the hit into the reference frame via the
cached TM-align transform. This is a pure geometric check, independent of the
ProLIF interaction-type scoring, intended as an added covariate for the
expert-calibrated filter model (fit_expert_filter_model.py): does the
"isosteric" atom actually sit where the phosphate sat, regardless of which
interaction types ProLIF detected.

Usage: python compute_phosphate_hit_distance.py
"""
import csv
import json
import os
import sqlite3
import sys
import warnings

warnings.filterwarnings("ignore")

from Bio.PDB import PDBParser

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PROLIF_V2_ROOT = os.path.join(PROJECT_ROOT, "ProLIF_v2")
# review.db is produced by the separate pair-review app, which is not part of
# this repo -- point this at your own copy to regenerate the distances CSV.
REVIEW_DB = os.path.join(PROLIF_V2_ROOT, "review_app", "data", "review.db")
POCKETS_DIR = os.path.join(PROLIF_V2_ROOT, "data", "pockets")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
RUN_ID = "3D_no_2.7_0.25_Xray_16_0.5_0.8_7.5_0.95_0.8"

sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "plip_isostere"))
import common as plip_common  # noqa: E402

_parser = PDBParser(QUIET=True)
_struct_cache = {}


def _load_site_atoms(site_id, chain, resnum, resname, atom_names):
    """Returns list of (x,y,z) for the named atoms of the given residue in the
    site's pocket PDB file. Caches the parsed structure per site_id."""
    if site_id not in _struct_cache:
        path = os.path.join(POCKETS_DIR, f"{site_id}.pdb")
        if not os.path.exists(path):
            _struct_cache[site_id] = None
        else:
            _struct_cache[site_id] = _parser.get_structure(site_id, path)
    struct = _struct_cache[site_id]
    if struct is None:
        return None, []

    wanted = set(atom_names)
    found = {}
    for model in struct:
        for ch in model:
            if ch.id != chain:
                continue
            for res in ch:
                if res.id[1] != int(resnum) or res.resname.strip() != resname:
                    continue
                for atom in res:
                    name = atom.get_name().strip()
                    if name in wanted:
                        found[name] = tuple(atom.get_coord())
        break  # single-model pocket PDB
    missing = wanted - set(found)
    return list(found.values()), sorted(missing)


def main():
    conn = sqlite3.connect(REVIEW_DB)
    cur = conn.cursor()
    cur.execute("""
        SELECT pair_id, ref_site, hit_site, ref_pdb, hit_pdb, ref_chain, ref_resname,
               ref_resnum, hit_chain, hit_resname, hit_resnum,
               ref_phosphate_atom_names, red_atom_names
        FROM pairs
    """)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    conn.close()
    print(f"Loaded {len(rows)} pairs from review pool")

    tm_clean = os.path.join(RESULTS_DIR, f"tmalign_results_{RUN_ID}_clean.json")
    tm_plain = os.path.join(RESULTS_DIR, f"tmalign_results_{RUN_ID}.json")
    plip_common.set_tmalign_json(tm_clean if os.path.exists(tm_clean) else tm_plain)

    out_rows = []
    n_ok, n_no_transform, n_missing_atoms = 0, 0, 0
    for i, vals in enumerate(rows):
        r = dict(zip(cols, vals))
        ref_phos_names = json.loads(r["ref_phosphate_atom_names"] or "[]")
        hit_iso_names = json.loads(r["red_atom_names"] or "[]")
        if not ref_phos_names or not hit_iso_names:
            continue

        ref_coords, ref_missing = _load_site_atoms(
            r["ref_site"], r["ref_chain"], r["ref_resnum"], r["ref_resname"], ref_phos_names)
        hit_coords, hit_missing = _load_site_atoms(
            r["hit_site"], r["hit_chain"], r["hit_resnum"], r["hit_resname"], hit_iso_names)

        if ref_coords is None or hit_coords is None or not ref_coords or not hit_coords:
            n_missing_atoms += 1
            continue

        transform = plip_common.get_transformation(r["ref_pdb"], r["hit_pdb"])
        if transform is None:
            n_no_transform += 1
            continue
        t, u = transform
        hit_coords_ref_frame = [plip_common.apply_transform(t, u, xyz) for xyz in hit_coords]

        min_dist = min(
            ((rx - hx) ** 2 + (ry - hy) ** 2 + (rz - hz) ** 2) ** 0.5
            for rx, ry, rz in ref_coords
            for hx, hy, hz in hit_coords_ref_frame
        )
        out_rows.append({
            "pair_id": r["pair_id"], "min_phosphate_hit_dist": round(min_dist, 3),
            "n_ref_phosphate_atoms": len(ref_coords), "n_hit_isosteric_atoms": len(hit_coords),
        })
        n_ok += 1
        if (i + 1) % 200 == 0:
            print(f"  [{i+1}/{len(rows)}] ok={n_ok} missing_atoms={n_missing_atoms} no_transform={n_no_transform}")

    print(f"\nDone: {n_ok} ok, {n_missing_atoms} missing atoms, {n_no_transform} no TM-align transform on file")

    out_path = os.path.join(SCRIPT_DIR, f"phosphate_hit_min_dist_{RUN_ID}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
