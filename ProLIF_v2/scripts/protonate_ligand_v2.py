"""
v2 of protonate_ligand.py. Writes to data/ligand_protonated_v2/ and never
touches protonate_ligand.py's own output, so both can be run side by side.

Fixes two cases where the original silently skipped ionization:

- Metal-coordinated ligands (HEM/HEC/HNI/SF4/...): Dimorphite-DL's ionized
  reference SMILES encodes metal-heteroatom coordination bonds (e.g.
  porphyrin-N to Fe) as RDKit DATIVE bonds, which raw PDB-derived
  connectivity never produces. The mismatch makes
  AssignBondOrdersFromTemplate fail for every metal-coordinated ligand,
  dropping it into the fallback path regardless of whether anything else is
  wrong with that structure.
- The fallback path (triggered whenever template matching fails, including
  by the above) never ran Dimorphite-DL at all except for a phosphate
  safety net, so every other ionizable group (carboxylate, sulfonate,
  tetrazole, ...) was left in its neutral, textbook CCD-reference form.

Fixed by stripping dative bonds from the ionized template before matching
(see `_strip_dative_bonds`), and by ionizing the fallback-resolved molecule
against its own canonical SMILES as a self-template -- reusing the same
template-transfer mechanism the normal path already uses, instead of
skipping ionization altogether. If self-template matching still fails, the
ligand keeps its raw/neutral charges and this is logged rather than
swallowed silently.

The `_deprotonate_terminal_phosphate_oh` safety net is applied uniformly
after ionization on both paths -- it patches a disclosed Dimorphite-DL
limitation (misses bridging phosphates in longer chains), not a gap in this
module's own logic.

Also adds `_fix_sulfonyl_valence`, the sulfur analog of
`_fix_phosphate_valence`: raw PDB bond perception gives a sulfonate/
sulfonamide/sulfone sulfur a bond-order sum of 4 instead of the correct 6,
which doesn't crash anything but leaves Dimorphite-DL unable to recognize
the group -- e.g. it will read an adjacent nitrogen as a plain amine and
wrongly protonate it. Must run before ionization, since the EWG-adjacent-
nitrogen correction below depends on seeing the real S=O bond.

`_revert_ewg_adjacent_cationic_n` is a general correction for a gap in
Dimorphite-DL's own rules: it has explicit exclusions for amide and primary/
secondary sulfonamide nitrogens (the adjacent C=O/S=O lowers their pKa below
7.4), but its sulfonamide rule requires an explicit N-H (missing tertiary
sulfonamides) and there's no equivalent rule for phosphoramide/phosphonamide
nitrogen at all -- those fall through to a generic basic-amine rule and get
wrongly protonated. This applies the same underlying principle (a nitrogen
sigma-bonded to an atom that is itself pi-bonded to oxygen isn't meaningfully
basic) uniformly across C/S/P instead of adding more per-group special cases.

`protonate_ligand()` returns a 3rd tuple element, `warnings`, from
`_check_implausible_charges`: any ligand still carrying an implausible
charge state after the above is surfaced in the log instead of passing
through silently.
"""
import csv
import json
import os

import gemmi
from dimorphite_dl import protonate_smiles
from rdkit import Chem
from rdkit.Chem import RWMol
from rdkit.Chem.AllChem import AssignBondOrdersFromTemplate

PROLIF_V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(PROLIF_V2_ROOT, "sample_manifest.csv")
SMILES_CACHE_PATH = os.path.join(PROLIF_V2_ROOT, "ligand_smiles.json")
RAW_DIR = os.path.join(PROLIF_V2_ROOT, "data", "raw")
TMP_DIR = os.path.join(PROLIF_V2_ROOT, "data", "ligand_tmp")
OUT_DIR = os.path.join(PROLIF_V2_ROOT, "data", "ligand_protonated_v2")  # NEW dir, never the original
IONIZE_PH = 7.4

os.makedirs(TMP_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

_ionized_smiles_cache = {}
_self_ionized_smiles_cache = {}


def _strip_dative_bonds(mol):
    """Returns a sanitized COPY of mol with every DATIVE bond converted to
    SINGLE. Does not mutate the input. See module docstring, change 1."""
    rw = RWMol(mol)
    changed = False
    for bond in rw.GetBonds():
        if bond.GetBondType() == Chem.BondType.DATIVE:
            bond.SetBondType(Chem.BondType.SINGLE)
            changed = True
    out = rw.GetMol()
    if changed:
        Chem.SanitizeMol(out)
    return out


def _deprotonate_terminal_phosphate_oh(mol):
    """Deprotonates a terminal phosphate -OH to -O[-]. Dimorphite-DL misses
    bridging phosphates in longer chains, so this patches that gap directly
    rather than relying on it."""
    changed = False
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "O" or atom.GetDegree() != 1 or atom.GetFormalCharge() != 0:
            continue
        bond = atom.GetBonds()[0]
        other = bond.GetOtherAtom(atom)
        if other.GetSymbol() != "P" or bond.GetBondTypeAsDouble() != 1.0:
            continue
        if atom.GetTotalNumHs() != 1:
            continue
        atom.SetFormalCharge(-1)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        changed = True
    return changed


def _deprotonate_remaining_phosphate_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    if not _deprotonate_terminal_phosphate_oh(mol):
        return smiles
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol)


def _revert_ewg_adjacent_cationic_n(mol):
    """In-place: neutralizes any cationic nitrogen directly bonded to a
    carbon, sulfur, or phosphorus atom that itself carries a double bond to
    oxygen. Returns True if anything changed.

    Dimorphite-DL's own SMARTS rules correctly except amide and
    primary/secondary sulfonamide nitrogens from protonation (the adjacent
    C=O/S=O lowers their pKa), but the sulfonamide rule requires an explicit
    N-H -- so it misses tertiary sulfonamides -- and there's no equivalent
    rule for phosphoramide/phosphonamide nitrogen at all. Both fall through
    to the generic basic-amine rule and get wrongly protonated.

    Rather than add more per-group special cases, this applies the
    underlying organic-chemistry principle directly: a nitrogen sigma-bonded
    to an atom that is itself pi-bonded to oxygen has its lone pair
    delocalized into that system and isn't meaningfully basic at
    physiological pH, regardless of whether the pi-bonded atom is carbon,
    sulfur, or phosphorus. It does not touch a nitrogen two bonds away from
    a C=O (e.g. an amino acid's own alpha-amino group, bonded to the
    alpha-carbon rather than the carbonyl carbon), which stays genuinely
    basic."""
    changed = False
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "N" or atom.GetFormalCharge() <= 0:
            continue
        for nbr in atom.GetNeighbors():
            if nbr.GetSymbol() not in ("C", "S", "P"):
                continue
            has_double_bonded_o = any(
                b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(nbr).GetSymbol() == "O"
                for b in nbr.GetBonds()
            )
            if has_double_bonded_o:
                atom.SetFormalCharge(atom.GetFormalCharge() - 1)
                atom.SetNumExplicitHs(max(0, atom.GetNumExplicitHs() - 1))
                changed = True
                break
    return changed


def _ionize_smiles_generic(key, smiles, cache):
    """Shared Dimorphite-DL ionization call used by both the resname-keyed
    (reference CCD) path and the instance-specific (fallback self-template)
    path."""
    if key in cache:
        return cache[key]
    variants = protonate_smiles(smiles, ph_min=IONIZE_PH, ph_max=IONIZE_PH, precision=0.0, max_variants=8)
    if not variants:
        result = smiles
    else:
        def net_charge(smi):
            mol = Chem.MolFromSmiles(smi)
            return Chem.GetFormalCharge(mol) if mol is not None else 0
        result = min(variants, key=net_charge)
        if len(variants) > 1:
            print(f"  [ionization] {key}: Dimorphite-DL returned {len(variants)} pH-{IONIZE_PH} "
                  f"states, using most-ionized: {result}")
    result = _deprotonate_remaining_phosphate_smiles(result)
    mol = Chem.MolFromSmiles(result)
    if mol is not None and _revert_ewg_adjacent_cationic_n(mol):
        Chem.SanitizeMol(mol)
        result = Chem.MolToSmiles(mol)
    cache[key] = result
    return result


def _ionize_smiles(resname, smiles):
    return _ionize_smiles_generic(resname, smiles, _ionized_smiles_cache)


def _fix_phosphate_valence(mol):
    """Raw PDB bond perception assigns every bond as single, so a phosphate
    phosphorus comes out under-valent. Promotes one terminal P-O single bond
    to double when the bond-order sum is too low."""
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "P":
            continue
        bond_order_sum = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
        if bond_order_sum >= 5:
            continue
        candidates = [b for b in atom.GetBonds()
                      if b.GetOtherAtom(atom).GetSymbol() == "O"
                      and b.GetOtherAtom(atom).GetDegree() == 1]
        if candidates:
            candidates[0].SetBondType(Chem.BondType.DOUBLE)


def _fix_sulfonyl_valence(mol):
    """Sulfur analog of _fix_phosphate_valence. Raw PDB bond perception
    assigns every bond as single, so a sulfonate/sulfonamide/sulfone sulfur
    (which needs two S=O double bonds, bond-order sum 6) comes out with a
    raw bond-order sum of only 4. This is not an invalid RDKit valence on
    its own (S(IV) is allowed), so nothing crashes -- but it leaves
    downstream chemistry (notably Dimorphite-DL's pKa site matching) blind
    to what the group actually is.

    Target number of double bonds to promote is based on the sulfur's total
    heavy-atom coordination (degree), not simply how many terminal oxygens
    are present: a 3-coordinate sulfinic acid (S bonded to C, =O, -OH) has
    the same 2 terminal-O count as a 4-coordinate sulfonate but should only
    get 1 promoted, not 2 -- promoting both overshoots the valid valence.
    degree >= 4 -> up to 2 doubles (sulfonate/sulfonamide/sulfone, S(VI));
    degree == 3 -> up to 1 double (sulfinic acid/sulfoxide, S(IV)); degree
    <= 2 -> untouched (thioether/thiol)."""
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "S":
            continue
        degree = atom.GetDegree()
        if degree >= 4:
            max_doubles = 2
        elif degree == 3:
            max_doubles = 1
        else:
            continue
        o_candidates = [b for b in atom.GetBonds()
                        if b.GetOtherAtom(atom).GetSymbol() == "O"
                        and b.GetOtherAtom(atom).GetDegree() == 1]
        if not o_candidates:
            continue
        target_doubles = min(max_doubles, len(o_candidates))
        existing_doubles = sum(1 for b in o_candidates if b.GetBondTypeAsDouble() == 2.0)
        n_needed = target_doubles - existing_doubles
        if n_needed <= 0:
            continue
        promotable = [b for b in o_candidates if b.GetBondTypeAsDouble() == 1.0]
        for b in promotable[:n_needed]:
            b.SetBondType(Chem.BondType.DOUBLE)
        # Chem.MolFromPDBFile bakes in an explicit H count at parse time,
        # computed from the pre-promotion (all-single) bond-order sum, so it
        # must be reset here or the atom ends up over-valent and
        # Chem.SanitizeMol pads it with spurious explicit H's.
        atom.SetNoImplicit(False)
        atom.SetNumExplicitHs(0)


def extract_ligand_pdb(pdb_id, chain_name, lig_resname, lig_resnum, out_path, search_dirs=None):
    """Extracts a single ligand residue (highest-occupancy altloc per atom)
    from the first matching structure file found in search_dirs and writes
    it to out_path as a standalone PDB."""
    search_dirs = search_dirs or [RAW_DIR]
    st = None
    for d in search_dirs:
        pdb_path = os.path.join(d, f"{pdb_id}.pdb")
        if os.path.exists(pdb_path):
            st = gemmi.read_structure(pdb_path)
            break
        cif_path = os.path.join(d, f"{pdb_id}.cif")
        if os.path.exists(cif_path):
            st = gemmi.read_structure(cif_path)
            break
    if st is None:
        return False, f"no .pdb or .cif for {pdb_id} in {search_dirs}"
    residue = None
    for model in st:
        for chain in model:
            if chain.name != chain_name:
                continue
            for res in chain:
                if res.name == lig_resname and res.seqid.num == lig_resnum:
                    residue = res
        break
    if residue is None:
        return False, f"{lig_resname} {lig_resnum} not found in chain {chain_name} of {pdb_id}"

    best_by_name = {}
    for atom in residue:
        prev = best_by_name.get(atom.name)
        if prev is None or atom.occ > prev.occ:
            best_by_name[atom.name] = atom

    out_st = gemmi.Structure()
    model = gemmi.Model("1")
    out_chain = gemmi.Chain(chain_name[:1] if chain_name else "L")
    new_res = gemmi.Residue()
    new_res.name = lig_resname
    new_res.seqid = gemmi.SeqId(lig_resnum, " ")
    for atom in best_by_name.values():
        a = atom.clone()
        a.altloc = "\0"
        new_res.add_atom(a)
    out_chain.add_residue(new_res)
    model.add_chain(out_chain)
    out_st.add_model(model)
    out_st.write_pdb(out_path)
    return True, None


def _stamp_missing_residue_info(mol, chain, resname, resnum):
    """Fills in PDB residue metadata for any atom that doesn't already have
    it (e.g. hydrogens added by Chem.AddHs), so the written PDB file has
    consistent chain/residue naming throughout."""
    counts = {}
    for atom in mol.GetAtoms():
        if atom.GetPDBResidueInfo() is not None:
            continue
        symbol = atom.GetSymbol()
        counts[symbol] = counts.get(symbol, 0) + 1
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f" {symbol}{counts[symbol]}".ljust(4)[:4])
        info.SetResidueName(resname)
        info.SetResidueNumber(resnum)
        info.SetChainId(chain)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)


# SMARTS probes for _check_implausible_charges -- generic valence/
# connectivity patterns, not a per-ligand-identity list.
_PROBE_NEUTRAL_CARBOXYLIC_ACID = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
_PROBE_NEUTRAL_SULFONIC_ACID = Chem.MolFromSmarts("[SX4](=O)(=O)[OX2H1]")
_PROBE_CATIONIC_SULFONAMIDE_N = Chem.MolFromSmarts("[N+][SX4](=O)(=O)")


def _check_implausible_charges(mol, resname):
    """Returns a list of short warning strings for anything that looks like
    a leftover/implausible charge-state problem."""
    warnings = []
    if mol.HasSubstructMatch(_PROBE_NEUTRAL_CARBOXYLIC_ACID):
        warnings.append(f"{resname}: still has a neutral carboxylic acid (-COOH) at pH {IONIZE_PH}")
    if mol.HasSubstructMatch(_PROBE_NEUTRAL_SULFONIC_ACID):
        warnings.append(f"{resname}: still has a neutral sulfonic acid (-SO3H) at pH {IONIZE_PH}")
    if mol.HasSubstructMatch(_PROBE_CATIONIC_SULFONAMIDE_N):
        warnings.append(f"{resname}: has an implausible cationic sulfonamide-type nitrogen (N+ -SO2-)")
    return warnings


def protonate_ligand(site, smiles_cache, search_dirs=None):
    """Returns (outcome, msg, warnings). outcome is one of
    cached/template/fallback/fallback_ionized/failed; warnings is a list
    (possibly empty) from _check_implausible_charges."""
    tmp_path = os.path.join(TMP_DIR, f"{site['site_id']}_raw_v2.pdb")
    out_path = os.path.join(OUT_DIR, f"{site['site_id']}_ligand.pdb")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return "cached", "already protonated, skipping", []

    chain, resname, resnum = site["chain"], site["lig_resname"], int(site["lig_resnum"])
    found, err = extract_ligand_pdb(site["pdb_id"], chain, resname, resnum, tmp_path, search_dirs)
    if not found:
        return "failed", err, []

    pdb_mol = Chem.MolFromPDBFile(tmp_path)
    if pdb_mol is None:
        return "failed", "RDKit could not parse extracted ligand", []

    smiles = smiles_cache.get(resname)
    outcome = "template"
    mol = None
    if smiles:
        # Some reference CCD SMILES themselves under-specify sulfonyl/
        # phosphoryl bond orders -- the same gap _fix_sulfonyl_valence/
        # _fix_phosphate_valence patch for raw PDB perception. Must run
        # before _ionize_smiles: the EWG-adjacent-cation correction needs to
        # see the real S=O/P=O bond to recognize an adjacent nitrogen as
        # non-basic, or the wrong cation gets assigned and never rechecked.
        fixable_smiles = smiles
        pre_mol = Chem.MolFromSmiles(smiles)
        if pre_mol is not None:
            _fix_phosphate_valence(pre_mol)
            _fix_sulfonyl_valence(pre_mol)
            Chem.SanitizeMol(pre_mol)
            fixable_smiles = Chem.MolToSmiles(pre_mol)
        ionized_smiles = _ionize_smiles(resname, fixable_smiles)
        template = Chem.MolFromSmiles(ionized_smiles) or Chem.MolFromSmiles(smiles)
        template_nodative = _strip_dative_bonds(template)
        try:
            mol = AssignBondOrdersFromTemplate(template_nodative, pdb_mol)
        except Exception:
            mol = None

    if mol is None:
        # Fallback: resolve topology from raw geometry first, then ionize it
        # via the same template-transfer mechanism, using the molecule's own
        # structure as the reference instead of skipping ionization.
        outcome = "fallback"
        mol = pdb_mol
        _fix_phosphate_valence(mol)
        _fix_sulfonyl_valence(mol)
        try:
            Chem.SanitizeMol(mol)
        except Exception as e:
            return "failed", f"fallback sanitization: {e}", []

        try:
            self_smiles = Chem.MolToSmiles(mol)
            self_ionized_smiles = _ionize_smiles_generic(self_smiles, self_smiles, _self_ionized_smiles_cache)
            self_template = Chem.MolFromSmiles(self_ionized_smiles)
            if self_template is not None:
                self_template = _strip_dative_bonds(self_template)
                mol_ionized = AssignBondOrdersFromTemplate(self_template, mol)
                mol = mol_ionized
                outcome = "fallback_ionized"
        except Exception as e:
            print(f"  [fallback-ionization] {site['site_id']}: self-template ionization failed "
                  f"({type(e).__name__}: {e}) -- keeping raw/neutral charges for this ligand")

        _deprotonate_terminal_phosphate_oh(mol)
    else:
        # Normal path already got the phosphate safety net via _ionize_smiles
        # -> _deprotonate_remaining_phosphate_smiles baked into the SMILES
        # before template matching, but apply it again directly on the mol
        # too -- harmless if already handled, and a safety net in case the
        # template transfer itself ever leaves one unresolved.
        _deprotonate_terminal_phosphate_oh(mol)

    warnings = _check_implausible_charges(mol, resname)

    mol_h = Chem.AddHs(mol, addCoords=True)
    _stamp_missing_residue_info(mol_h, chain, resname, resnum)
    Chem.MolToPDBFile(mol_h, out_path)
    return outcome, os.path.basename(out_path), warnings


def main():
    with open(MANIFEST_PATH) as f:
        sites = list(csv.DictReader(f))
    smiles_cache = json.load(open(SMILES_CACHE_PATH))

    print(f"Protonating {len(sites)} ligands (v2, writing to {OUT_DIR})...")
    outcomes = {}
    all_warnings = []
    for site in sites:
        outcome, msg, warnings = protonate_ligand(site, smiles_cache)
        print(f"  {site['site_id']}: {outcome} ({msg})")
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        all_warnings.extend(warnings)

    print(f"\nDone. {outcomes}")
    print(f"{len(all_warnings)} implausible-charge warnings logged")


if __name__ == "__main__":
    main()
