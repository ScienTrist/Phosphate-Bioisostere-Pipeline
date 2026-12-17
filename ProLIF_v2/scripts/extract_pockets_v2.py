"""
v2 of extract_pockets.py -- ONLY change: LIGAND_DIR and POCKETS_DIR point at
the _v2 siblings (data/ligand_protonated_v2/, data/pockets_v2/) instead of
the original, shared caches, so pocket regeneration for the protonation-fix
rerun never reads from or writes into the original data/ligand_protonated/ or
data/pockets/. PROTEIN_DIR is UNCHANGED (data/protein_protonated/) -- protein
protonation is untouched by the ligand-protonation fix, so it's correct (and
far cheaper) to keep reusing the existing cache rather than regenerate it.

Everything else -- merge_ligand_into_protein, find_ligand, CONECT handling,
extract_pocket, main() -- is an exact copy of extract_pockets.py. See that
module's docstring for the full rationale (native-frame extraction, CONECT
preservation, the hit_5XFW_MLI_405 multi-reference bug this format already
fixed, etc.) -- none of that changes here.
"""
import csv
import json
import os
import sys
import time

import gemmi


PROLIF_V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(PROLIF_V2_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from utils import fmt_eta  # noqa: E402
from protonate_protein import chainmap_path  # noqa: E402

MANIFEST_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROLIF_V2_ROOT, "sample_manifest.csv")
PROTEIN_DIR = os.path.join(PROLIF_V2_ROOT, "data", "protein_protonated")  # unchanged, reused as-is
LIGAND_DIR = os.path.join(PROLIF_V2_ROOT, "data", "ligand_protonated_v2")  # CHANGED
POCKETS_DIR = os.path.join(PROLIF_V2_ROOT, "data", "pockets_v2")  # CHANGED

os.makedirs(POCKETS_DIR, exist_ok=True)
RADIUS = 10.0


def merge_ligand_into_protein(protein_st, ligand_st, chain_name, lig_resnum):
    """Unchanged from extract_pockets.py."""
    ligand_residue = None
    for model in ligand_st:
        for chain in model:
            for res in chain:
                ligand_residue = res
        break
    if ligand_residue is None:
        return None

    out_st = gemmi.Structure()
    out_model = gemmi.Model("1")
    for model in protein_st:
        for chain in model:
            new_chain = gemmi.Chain(chain.name)
            for res in chain:
                if chain.name == chain_name and res.seqid.num == lig_resnum:
                    continue
                new_chain.add_residue(res.clone(), -1)
            if chain.name == chain_name:
                new_chain.add_residue(ligand_residue.clone(), -1)
            out_model.add_chain(new_chain)
        break
    out_st.add_model(out_model)
    return out_st


def find_ligand(structure, chain_name, lig_resnum):
    """Unchanged from extract_pockets.py."""
    for model in structure:
        for chain in model:
            if chain.name != chain_name:
                continue
            for res in chain:
                if res.seqid.num == lig_resnum:
                    return res
        break
    return None


def _parse_ligand_bonds(ligand_path):
    """Unchanged from extract_pockets.py."""
    names = {}
    with open(ligand_path) as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith(("ATOM", "HETATM")):
            names[int(line[6:11])] = line[12:16].strip()

    orders = {}
    for line in lines:
        if not line.startswith("CONECT"):
            continue
        body = line.rstrip("\n")
        serials = [int(body[i:i + 5]) for i in range(6, len(body), 5) if body[i:i + 5].strip()]
        if len(serials) < 2:
            continue
        center = serials[0]
        if center not in names:
            continue
        for partner in set(serials[1:]):
            if partner not in names:
                continue
            order = serials[1:].count(partner)
            key = tuple(sorted((names[center], names[partner])))
            orders[key] = max(orders.get(key, 0), order)
    return orders


def _write_ligand_conect(out_path, bonds, chain_name, lig_resnum):
    """Unchanged from extract_pockets.py."""
    serial_by_name = {}
    with open(out_path) as f:
        pdb_lines = f.readlines()
    for line in pdb_lines:
        if line.startswith(("ATOM", "HETATM")) and line[21] == chain_name and int(line[22:26]) == lig_resnum:
            serial_by_name[line[12:16].strip()] = int(line[6:11])

    partners = {}
    for (n1, n2), order in bonds.items():
        if n1 not in serial_by_name or n2 not in serial_by_name:
            continue
        s1, s2 = serial_by_name[n1], serial_by_name[n2]
        partners.setdefault(s1, []).extend([s2] * order)
        partners.setdefault(s2, []).extend([s1] * order)

    conect_lines = []
    for serial in sorted(partners):
        entries = sorted(partners[serial])
        for i in range(0, len(entries), 4):
            chunk = entries[i:i + 4]
            conect_lines.append("CONECT" + f"{serial:>5}" + "".join(f"{p:>5}" for p in chunk) + "\n")

    if not conect_lines:
        return 0
    end_idx = next((i for i, line in enumerate(pdb_lines) if line.startswith("END")), len(pdb_lines))
    pdb_lines[end_idx:end_idx] = conect_lines
    with open(out_path, "w") as f:
        f.writelines(pdb_lines)
    return len(serial_by_name)


def extract_pocket(site):
    """Unchanged from extract_pockets.py except LIGAND_DIR/POCKETS_DIR (module
    constants above)."""
    protein_path = os.path.join(PROTEIN_DIR, f"{site['pdb_id']}_protein.pdb")
    ligand_path = os.path.join(LIGAND_DIR, f"{site['site_id']}_ligand.pdb")
    out_path = os.path.join(POCKETS_DIR, f"{site['site_id']}.pdb")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"  {site['site_id']}: already extracted, skipping")
        return True
    if not os.path.exists(protein_path) or not os.path.exists(ligand_path):
        print(f"  {site['site_id']}: FAILED (missing protonated protein or ligand)")
        return False

    protein_st = gemmi.read_structure(protein_path)
    ligand_st = gemmi.read_structure(ligand_path)
    chain, resname, resnum = site["chain"], site["lig_resname"], int(site["lig_resnum"])

    map_path = chainmap_path(site["pdb_id"])
    if os.path.exists(map_path):
        with open(map_path) as f:
            chain = json.load(f).get(chain, chain)

    merged = merge_ligand_into_protein(protein_st, ligand_st, chain, resnum)
    if merged is None:
        print(f"  {site['site_id']}: FAILED (no ligand residue in {ligand_path})")
        return False

    ligand = find_ligand(merged, chain, resnum)
    if ligand is None:
        print(f"  {site['site_id']}: FAILED (merged ligand not found at {chain}/{resname}/{resnum})")
        return False
    lig_pos = [a.pos for a in ligand]

    out_st = gemmi.Structure()
    out_model = gemmi.Model("1")
    n_residues = 0
    for model in merged:
        for mchain in model:
            kept = [res.clone() for res in mchain
                    if any(any(a.pos.dist(lp) <= RADIUS for lp in lig_pos) for a in res)]
            if not kept:
                continue
            new_chain = gemmi.Chain(mchain.name)
            for res in kept:
                new_chain.add_residue(res, -1)
            out_model.add_chain(new_chain)
            n_residues += len(kept)
        break
    out_st.add_model(out_model)
    out_st.setup_entities()
    out_st.write_pdb(out_path)

    bonds = _parse_ligand_bonds(ligand_path)
    n_bonded_atoms = _write_ligand_conect(out_path, bonds, chain, resnum)
    conect_note = f", {n_bonded_atoms} ligand atoms CONECT'd" if n_bonded_atoms else ", NO ligand CONECT written"
    print(f"  {site['site_id']}: {n_residues} residues -> {os.path.basename(out_path)}{conect_note}")
    return True


def main():
    with open(MANIFEST_PATH) as f:
        sites = list(csv.DictReader(f))

    total = len(sites)
    print(f"Extracting {total} pockets (radius={RADIUS} A) from merged protein+ligand structures...")
    t0 = time.time()
    ok = fail = 0
    for i, site in enumerate(sites, 1):
        try:
            success = extract_pocket(site)
        except Exception as e:
            print(f"  {site['site_id']}: FAILED {type(e).__name__}: {e}")
            success = False
        ok += success
        fail += not success
        elapsed = time.time() - t0
        eta = elapsed / i * (total - i) if i else 0
        print(f"    [{i}/{total} {100*i/total:3.0f}%  ok={ok} fail={fail}] ETA {fmt_eta(eta)}")
    print(f"\nDone. {ok}/{total} pockets extracted, {fail} failed.")


if __name__ == "__main__":
    main()
