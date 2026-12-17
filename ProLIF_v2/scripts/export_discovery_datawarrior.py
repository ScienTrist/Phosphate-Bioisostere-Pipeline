"""
DataWarrior export for the discover_candidates.py-based pipeline -- the
discovery-run equivalent of export_ifg_dataset_datawarrior.py's native .dwar
output (full ligand SMILES rendered inline, with the isosteric-matched
fraction painted directly onto the structure via DataWarrior's own
atomColorInfo mechanism), but reading straight from
prolif_discovery_results_{run_id}.json + prolif_fingerprint_from_discovery_
{run_id}.pkl instead of the old, deprecated full_manifest.csv/
ifg_prolif_dataset_*.csv chain.

Reuses the exact same atom-marking machinery build_pool_from_discovery.py
already uses for PHIP's own red/purple highlighting (export_prolif_
datawarrior.matched_hit_atom_indices/build_hit_ligand_mol/expand_to_
functional_groups, with forced_p_idx taken from the assignment's own
ref_p_idx -- the single greedy decision discover_candidates.py already made,
never re-derived independently), plus generate_highlighted_pngs.
atom_color_cell() (already a clean, dataset-CSV-independent function) and
smiles_to_idcode.IdcodeConverter for the native inline-structure encoding.

Deliberately does NOT reproduce export_ifg_dataset_datawarrior.py's
cross-dataset IFG-group ranking/sorting (summarize_ifg_groups.build_groups) --
that machinery keys off ifg_group_type_smiles/ifg_group_atoms_smiles columns
that only exist in the old build_ifg_prolif_dataset.py output. Rows here are
sorted by score instead, same convention export_prolif_datawarrior.py used.

Usage: python export_discovery_datawarrior.py [--run-id ID] [--limit N]
                                               [--min-score S] [--out path]
"""
import argparse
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
from utils import fmt_eta  # noqa: E402
from export_to_datawarrior import CRYSTALLOGRAPHIC_SOLVENTS  # noqa: E402
from export_prolif_datawarrior import (  # noqa: E402
    matched_hit_atom_indices, build_hit_ligand_mol,
    expand_to_functional_groups, atom_names,
)
from generate_highlighted_pngs import atom_color_cell  # noqa: E402
from smiles_to_idcode import IdcodeConverter  # noqa: E402

from rdkit import Chem  # noqa: E402

RUN_ID_DEFAULT = "3D_no_2.7_0.25_Xray_16_0.5_0.8_7.5_0.95_0.8_ionized7.4"

LIGAND_PROTONATED_DIR = os.path.join(PROLIF_V2_ROOT, "data", "ligand_protonated")


def build_better_hit_ligand_mol(hit_row):
    """Loads the same ligand structure protonate_ligand.py already built for
    this site (ligand_protonated/{site_id}_ligand.pdb), with correct bond
    orders/formal charges via Dimorphite-DL ionization + RDKit
    AssignBondOrdersFromTemplate against the real PDB Chemical Component
    Dictionary reference SMILES -- instead of build_hit_ligand_mol()'s
    MDAnalysis distance-guessed bonds, which can produce garbled or even
    empty structures for ligands its bond-guesser doesn't handle well (e.g.
    vanadium-containing ones). Chem.MolFromPDBFile reads this file's real
    CONECT records rather than re-guessing bonds from distance, since
    protonate_ligand.py's own writer always includes them.

    Returns (mol, err) -- mol is None with a reason string if the file is
    missing or doesn't parse; callers should fall back to
    build_hit_ligand_mol()'s mol in that case rather than fail the row."""
    path = os.path.join(LIGAND_PROTONATED_DIR, f"{hit_row['site_id']}_ligand.pdb")
    if not os.path.exists(path):
        return None, f"no ligand_protonated file at {path}"
    mol = Chem.MolFromPDBFile(path, removeHs=True)
    if mol is None:
        return None, f"RDKit could not parse {path}"
    return mol, None


def _pdb_atom_name(mol, idx):
    info = mol.GetAtomWithIdx(idx).GetPDBResidueInfo()
    return info.GetName().strip() if info is not None else None


def remap_atom_indices_by_name(idxs, mol_from, mol_to):
    """Maps a set of atom indices in mol_from onto their counterparts in
    mol_to, matched by PDB atom name (both mols ultimately derive from the
    same deposited ligand instance's own atom naming, preserved end-to-end
    through extract_ligand_pdb/merge_ligand_into_protein/protonate_ligand.py
    alike). Returns (mapped_idxs, ok): ok is False if any input index has no
    name or no match in mol_to -- callers should fall back to the original
    mol entirely in that case rather than silently highlight a partial/wrong
    atom set."""
    name_to_idx_to = {}
    for a in mol_to.GetAtoms():
        name = _pdb_atom_name(mol_to, a.GetIdx())
        if name:
            name_to_idx_to[name] = a.GetIdx()
    mapped = set()
    for i in idxs:
        name = _pdb_atom_name(mol_from, i)
        if name is None or name not in name_to_idx_to:
            return set(), False
        mapped.add(name_to_idx_to[name])
    return mapped, True

IDCODE_COLUMNS = {"SMILES"}
ATOM_COLOR_COLUMN = "SMILES_Highlight"
ATOM_COLOR_PARENT = "SMILES"

HEADER = [
    "SMILES", ATOM_COLOR_COLUMN, "Mimic", "Ref_Ligand", "Ref_PDB", "Hit_PDB",
    "Ref_Site", "Hit_Site", "ProLIF_PLIF_Score", "ProLIF_PLIF_Score_With_VdW",
    "Ref_P_Idx", "N_CA_Mapped", "Pocket_RMSD", "Isosteric_Atom_Names",
    "Isosteric_Heavy_Atoms", "Total_Heavy_Atoms", "Isosteric_Fraction",
    "Crystallographic_Solvent",
]


def _site_row(pdb, chain, lig, num, site_id):
    """Same dict shape build_pool_from_discovery.py's manifest[...] entries
    use -- already proven against matched_hit_atom_indices/build_hit_ligand_mol
    in production (PHIP's own red/purple highlighting)."""
    return {"site_id": site_id, "pdb_id": pdb, "chain": chain, "lig_resnum": num, "lig_resname": lig}


def write_dwar(out_path, header, data_rows):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write("<datawarrior-fileinfo>\r\n")
        f.write('<version="3.2">\r\n')
        f.write(f'<created="{int(time.time() * 1000)}">\r\n')
        f.write(f'<rowcount="{len(data_rows)}">\r\n')
        f.write("</datawarrior-fileinfo>\r\n")
        f.write("<column properties>\r\n")
        for name in IDCODE_COLUMNS:
            f.write(f'<columnName="{name}">\r\n')
            f.write('<columnProperty="specialType\tidcode">\r\n')
        f.write(f'<columnName="{ATOM_COLOR_COLUMN}">\r\n')
        f.write('<columnProperty="specialType\tatomColorInfo">\r\n')
        f.write(f'<columnProperty="parent\t{ATOM_COLOR_PARENT}">\r\n')
        f.write("</column properties>\r\n")
        import csv as _csv
        writer = _csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(data_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    parser.add_argument("--limit", type=int, default=200,
                         help="max pairs to process, sorted by ProLIF PLIF score descending (0 = no limit)")
    parser.add_argument("--min-score", type=float, default=0.0,
                         help="skip pairs with prolif_plif_score below this")
    parser.add_argument("--out", default=None)
    parser.add_argument("--tmalign", default=None,
                         help="Override path to tmalign_results_*.json (defaults to the "
                              "_clean.json for the TM-align run this run_id's TM-align stage used)")
    args = parser.parse_args()

    tm_path = args.tmalign
    if tm_path is None:
        base_tm_run_id = args.run_id.replace("_ionized7.4", "")  # discovery run_id may carry a suffix the TM-align run itself doesn't
        results_dir = os.path.join(PROJECT_ROOT, "results")
        clean = os.path.join(results_dir, f"tmalign_results_{base_tm_run_id}_clean.json")
        plain = os.path.join(results_dir, f"tmalign_results_{base_tm_run_id}.json")
        tm_path = clean if os.path.exists(clean) else plain
    if not os.path.exists(tm_path):
        print(f"Error: TM-align results file not found: {tm_path} (pass --tmalign explicitly)")
        sys.exit(1)
    plip_common.set_tmalign_json(tm_path)

    discovery_json = os.path.join(DISCOVERY_DIR, f"prolif_discovery_results_{args.run_id}.json")
    fp_pickle = os.path.join(DISCOVERY_DIR, f"prolif_fingerprint_from_discovery_{args.run_id}.pkl")
    out_path = args.out or os.path.join(RESULTS_DIR, f"discovery_isostere_datawarrior_{args.run_id}.dwar")

    for p in (discovery_json, fp_pickle):
        if not os.path.exists(p):
            print(f"Error: {p} not found.")
            sys.exit(1)

    with open(discovery_json, encoding="utf-8") as f:
        assignments = json.load(f)
    print(f"Loaded {len(assignments)} winning assignments from {discovery_json}")

    assignments = [a for a in assignments if a.get("prolif_plif_score") is not None
                   and float(a["prolif_plif_score"]) >= args.min_score]
    assignments.sort(key=lambda a: float(a["prolif_plif_score"]), reverse=True)
    if args.limit:
        assignments = assignments[:args.limit]

    print(f"Loading discovery fingerprint pickle from {fp_pickle} ...")
    import prolif as plf
    fp = plf.Fingerprint.from_pickle(fp_pickle)
    ifp_by_site = dict(zip(fp.site_ids, fp.ifp.values()))

    idcode = IdcodeConverter()
    ref_group_cache = {}
    hit_mol_cache = {}
    better_mol_cache = {}
    data_rows = []
    n_ok = n_fail = n_highlight = n_better_mol = 0
    t0 = time.time()
    total = len(assignments)
    print(f"Marking isosteric atoms for {total} pairs (limit={args.limit or 'none'}, min_score={args.min_score}) ...")

    for i, a in enumerate(assignments, 1):
        ref_sid = f"ref_{a['ref']}_{a['ref_lig']}_{a['ref_num']}"
        hit_sid = f"hit_{a['hit']}_{a['mimic']}_{a['mimic_num']}"
        ref_row = _site_row(a["ref"], a["ref_chain"], a["ref_lig"], a["ref_num"], ref_sid)
        hit_row = _site_row(a["hit"], a["mimic_chain"], a["mimic"], a["mimic_num"], hit_sid)

        elapsed = time.time() - t0
        eta = elapsed / i * (total - i) if i else 0
        progress = f"[{i}/{total} {100*i/total:3.0f}%  ok={n_ok} fail={n_fail}]"

        hit_ifp = ifp_by_site.get(hit_sid)
        if hit_ifp is None:
            n_fail += 1
            print(f"  {progress} FAIL {ref_sid} vs {hit_sid}: not in discovery fingerprint pickle (ETA {fmt_eta(eta)})")
            continue

        try:
            red_idxs, score, err = matched_hit_atom_indices(
                ref_row, hit_row, hit_ifp, fp, ref_group_cache, forced_p_idx=a["ref_p_idx"])
            if err:
                n_fail += 1
                print(f"  {progress} FAIL {ref_sid} vs {hit_sid}: {err} (ETA {fmt_eta(eta)})")
                continue

            if hit_sid not in hit_mol_cache:
                hit_mol_cache[hit_sid] = build_hit_ligand_mol(hit_row)
            lig_mol, mol_err = hit_mol_cache[hit_sid]
            if lig_mol is None:
                n_fail += 1
                print(f"  {progress} FAIL {ref_sid} vs {hit_sid}: {mol_err} (ETA {fmt_eta(eta)})")
                continue

            # red_idxs is computed above against lig_mol (the SAME
            # MDAnalysis-built mol run_prolif.py's own fingerprinting used --
            # its atom indices are baked into the cached fingerprint pickle's
            # metadata, so this can't be swapped out). But lig_mol's own bond
            # orders/charges come from MDAnalysis's distance-guessed/inferred
            # bonds on raw 3D coordinates, which is unreliable (confirmed:
            # produces garbled/incomplete structures for a meaningful minority
            # of ligands, e.g. QZE, UVC -- see build_better_hit_ligand_mol's
            # docstring). Swap the DISPLAYED structure to the already-correct
            # ligand_protonated mol whenever it's available and the isosteric
            # atom indices can be cleanly remapped onto it by atom name;
            # otherwise fall back to lig_mol exactly as before, unchanged.
            if hit_sid not in better_mol_cache:
                better_mol_cache[hit_sid] = build_better_hit_ligand_mol(hit_row)
            better_mol, better_err = better_mol_cache[hit_sid]
            display_mol, display_idxs = lig_mol, red_idxs
            if better_mol is not None:
                mapped_idxs, ok = remap_atom_indices_by_name(red_idxs, lig_mol, better_mol)
                if ok:
                    display_mol, display_idxs = better_mol, mapped_idxs
                    n_better_mol += 1

            expanded_idxs = expand_to_functional_groups(display_mol, display_idxs)
            purple_idxs = expanded_idxs - display_idxs

            full_smiles = Chem.MolToSmiles(Chem.RemoveHs(display_mol), canonical=True)
            total_heavy = sum(1 for at in display_mol.GetAtoms() if at.GetAtomicNum() > 1)
            iso_heavy = sum(1 for idx in expanded_idxs if display_mol.GetAtomWithIdx(idx).GetAtomicNum() > 1)
            fraction = iso_heavy / total_heavy if total_heavy else 0.0
            names = atom_names(display_mol, display_idxs)

            smiles_idcode = idcode.smiles_to_idcode(full_smiles)
            if not smiles_idcode:
                # OpenChemLib's SmilesParser doesn't understand RDKit's extended
                # stereo descriptors for higher-coordination centers (e.g. "@TB11"
                # trigonal-bipyramidal, "@OH21" octahedral -- both seen on this
                # project's vanadium/tungsten-containing ligands), confirmed
                # directly: "unexpected character inside brackets: 'T'". Affects
                # only 3/1602 rows. Retrying without isomeric info loses the
                # stereo descriptor but keeps the real structure, rather than
                # leaving the cell (and the whole row's displayed chemistry)
                # empty over a handful of hypervalent metal centers.
                full_smiles = Chem.MolToSmiles(Chem.RemoveHs(display_mol), canonical=True, isomericSmiles=False)
                smiles_idcode = idcode.smiles_to_idcode(full_smiles)

            highlight = atom_color_cell(display_mol, full_smiles, display_idxs, purple_idxs, idcode)
            if highlight is None:
                highlight = ""  # recomputed SMILES mismatch -- see atom_color_cell's own docstring; skip coloring, keep the row
            n_highlight += bool(highlight)

        except Exception as e:
            n_fail += 1
            print(f"  {progress} FAIL {ref_sid} vs {hit_sid}: {type(e).__name__}: {e} (ETA {fmt_eta(eta)})")
            continue

        n_ok += 1
        mimic = a["mimic"]
        print(f"  {progress} {a['ref']}/{a['hit']} ({mimic}): ProLIF_PLIF={score:.3f}  "
              f"isosteric={iso_heavy}/{total_heavy} heavy atoms [{','.join(names) or 'none'}] (ETA {fmt_eta(eta)})")

        data_rows.append([
            smiles_idcode, highlight, mimic, a["ref_lig"], a["ref"], a["hit"],
            ref_sid, hit_sid,
            round(a["prolif_plif_score"], 3), round(a["prolif_plif_score_with_vdw"], 3),
            a["ref_p_idx"], a.get("n_ca_mapped", ""), round(a.get("pocket_rmsd", 0.0), 3),
            ", ".join(names), iso_heavy, total_heavy, round(fraction, 3),
            "Yes" if mimic in CRYSTALLOGRAPHIC_SOLVENTS else "No",
        ])

    write_dwar(out_path, HEADER, data_rows)

    print(f"\n{n_ok}/{total} pairs marked, {n_fail} failed, {n_highlight} with inline atom-color highlighting, "
          f"{n_better_mol} using the ligand_protonated structure (vs. {n_ok - n_better_mol} falling back to "
          f"the MDAnalysis-reconstructed one).")
    print(f"Wrote {out_path}")
    print("Open by double-clicking the .dwar -- SMILES renders inline immediately, with the "
          "isosteric fraction (orange = ProLIF-matched atoms, magenta = same-functional-group "
          "completion) painted directly onto the structure. No import wizard, no manual column setup.")


if __name__ == "__main__":
    main()
