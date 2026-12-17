from rdkit import Chem
from rdkit import rdBase

# Suppress RDKit console noise for unparseable organometallic SMILES
rdBase.DisableLog('rdApp.*')

# Pre-compiled SMARTS for Phosphorus bonded to 4 atoms that are each
# either Oxygen or Nitrogen (matches the 3D method's neighbor criterion --
# any combination of O/N, not a fixed ratio). Uses atomic-number queries
# (#7/#8) rather than element symbols (N/O): uppercase element symbols in
# SMARTS match ALIPHATIC atoms only, silently missing a phosphorus bonded
# to an AROMATIC ring nitrogen (e.g. an imidazole-type n) -- confirmed
# directly on A1CGJ/A1CWA/EQ1/etc., all real P-N bonds to an aromatic
# nitrogen that the element-symbol form missed. #7/#8 match both aromatic
# and aliphatic forms of N/O.
PHOSPHATE_SMARTS = Chem.MolFromSmarts('P(~[#7,#8])(~[#7,#8])(~[#7,#8])~[#7,#8]')

def has_phosphate_2d(mol):
    """
    Checks if a molecule contains a phosphate group in 2D using SMARTS.
    Matches Phosphorus bonded to 4 atoms that are each either Oxygen or
    Nitrogen (any combination of the two, matching the 3D method).
    """
    if mol is not None:
        return mol.HasSubstructMatch(PHOSPHATE_SMARTS)
    return False

def get_phosphate_ligands_2d(smi_file, mode="all", stage_counts=None, failures=None):
    """
    Reads a SMILES file and returns a set of component IDs for ligands
    that contain a phosphate group.

    Modes:
    - "all": Returns all phosphate-containing ligands.
    - "no_po4": Returns all phosphate-containing ligands except simple phosphates (PO4, PI, 2HP, PO3).

    The file is expected to be tab-separated: SMILES, ID, Name.

    stage_counts: optional dict this function fills in place -- "in" (total
    lines read), "dropped_malformed_line" (fewer than 2 tab-separated
    fields), "dropped_mode_simple_phosphate", "dropped_unparseable_smiles"
    (RDKit couldn't parse the SMILES at all -- a distinct, more interesting
    failure than "no phosphate group"), "dropped_no_phosphate", "kept".
    failures: optional list this function appends {"phase", "site", "reason"}
    dicts to, in the same shape write_failure_log (src/utils.py) expects.
    """
    phosphate_ligands = set()
    simple_phosphates = {"PO4", "PI", "2HP", "PO3"}
    n_in = n_malformed = n_mode_dropped = n_unparseable = n_no_phosphate = 0

    def _fail(comp_id, reason):
        if failures is not None:
            failures.append({"phase": "step1_ligand_detection", "site": comp_id, "reason": reason})

    try:
        with open(smi_file, 'r') as f:
            for line in f:
                n_in += 1
                parts = line.strip().split('\t')
                if len(parts) < 2:
                    n_malformed += 1
                    continue

                smiles = parts[0]
                comp_id = parts[1]

                # Filtering if mode is no_po4
                if mode == "no_po4" and comp_id in simple_phosphates:
                    n_mode_dropped += 1
                    _fail(comp_id, "excluded by no_po4 mode (simple phosphate)")
                    continue

                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    n_unparseable += 1
                    _fail(comp_id, "RDKit could not parse SMILES")
                    continue
                if has_phosphate_2d(mol):
                    phosphate_ligands.add(comp_id)
                else:
                    n_no_phosphate += 1
                    _fail(comp_id, "no phosphate substructure match")
    except FileNotFoundError:
        print(f"Error: {smi_file} not found.")

    if stage_counts is not None:
        stage_counts["in"] = n_in
        stage_counts["dropped_malformed_line"] = n_malformed
        stage_counts["dropped_mode_simple_phosphate"] = n_mode_dropped
        stage_counts["dropped_unparseable_smiles"] = n_unparseable
        stage_counts["dropped_no_phosphate"] = n_no_phosphate
        stage_counts["kept"] = len(phosphate_ligands)

    return phosphate_ligands
