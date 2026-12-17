# Phosphate-Binding-Site Isostere Discovery

A structural-bioinformatics pipeline for finding functional *isosteres* of
phosphate groups: non-phosphate chemical motifs that reproduce a reference
phosphate's protein-interaction pattern in an unrelated binding site.

Given the PDB, the pipeline:

1. Selects high-quality, non-redundant reference structures containing a
   phosphate-like ligand.
2. Finds homologous structures whose equivalent binding site is occupied by
   a *different* (non-phosphate) ligand, via sequence search + structural
   superposition (TM-align).
3. Protonates every ligand/protein at physiological pH and computes
   protein-ligand interaction fingerprints (ProLIF) for both the reference
   phosphate and the candidate isostere.
4. Scores and ranks candidates by how well their interaction fingerprint
   reproduces the reference phosphate's own.
5. Clusters the surviving candidates into isosteric functional-group motifs
   for review and export (DataWarrior).

See `docs/METHODOLOGY.md` for the detailed parameters at each stage.

## Setup

Three things are **not** included in this repository and must be set up by
hand before the first run: the input data, MMseqs2 and TM-align.

### 1. Python packages

Python 3.12 or newer:

```
pip install -r requirements.txt
```

This also installs PDB2PQR, whose `pdb2pqr30` command must be on your `PATH`.
The DataWarrior exports additionally need [DataWarrior](https://openmolecules.org/datawarrior/)
installed in `C:\Program Files\DataWarrior` (the path is set in
`ProLIF_v2/scripts/smiles_to_idcode.py`).

### 2. Input data (add manually)

Create a `data/` folder in the repository root and put these files in it,
with exactly these names:

| File | Size | Where to get it |
| --- | --- | --- |
| `data/components.cif` | ~500 MB | PDB Chemical Component Dictionary: download and unpack [components.cif.gz](https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz) |
| `data/pdb_proteins_all.fasta` | ~400 MB | All PDB protein sequences: made from [pdb_seqres.txt.gz](https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz), see below |
| `data/Components-smiles-stereo-cactvs.smi` | ~7 MB | Ligand SMILES: [direct download](https://files.wwpdb.org/pub/pdb/data/monomers/Components-smiles-stereo-cactvs.smi). Only used by the `2D` / `2D+3D` ligand detection modes and by `scripts/main.py` |

From a Linux or WSL shell in the repository root:

```bash
mkdir -p data && cd data
wget https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz
wget https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz
wget https://files.wwpdb.org/pub/pdb/data/monomers/Components-smiles-stereo-cactvs.smi
gunzip components.cif.gz pdb_seqres.txt.gz
# keep only the protein sequences
awk '/^>/{keep=/mol:protein/} keep' pdb_seqres.txt > pdb_proteins_all.fasta
```

These files are updated weekly, so a new download gives slightly different
results from the original run. The protein structures themselves do not need
to be added: the pipeline downloads them from RCSB into `data/structures/`.

### 3. MMseqs2 (set up manually)

Install [MMseqs2](https://github.com/soedinglab/MMseqs2) (homolog search and
clustering). On Windows it must be installed inside WSL, because the pipeline
calls it through `wsl`.

Then set the path to your own `mmseqs` program: it is the default value of
`mmseqs_bin` in `MMseqsHandler.__init__`, at the top of
`src/mmseqs_handler.py`. The value in the repository is the original
developer's path and will not work on another computer.

### 4. TM-align (set up manually)

Build [TM-align](https://zhanggroup.org/TM-align/) (structural superposition)
and place the program at `scripts/shell/TMalign`. On Windows this must be the
Linux build, because it is also called through WSL:

```bash
cd scripts/shell
wget https://zhanggroup.org/TM-align/TMalign.cpp
g++ -static -O3 -ffast-math -o TMalign TMalign.cpp -lm
```

On Ubuntu/WSL, `bash scripts/shell/setup_wsl.sh` does this step and installs
the Python packages. It does not install MMseqs2 or download the input data.

## Running the pipeline

Entry points, roughly in the order you'd use them:

| Script | Purpose |
| --- | --- |
| `scripts/main_prolif.py` | Full pipeline, start to finish: structure search -> homolog enrichment -> TM-align -> ProLIF-based discovery/scoring -> isosteric motif clustering. The canonical entry point. |
| `scripts/main.py` | Earlier pipeline variant (homebrew PLIF scorer instead of ProLIF); kept for comparison, not the recommended path. |
| `ProLIF_v2/scripts/datawarrior_exports/` | Exports a scored/curated dataset to DataWarrior for interactive exploration. |

The `data/`, `cache/` and `results/` directories are gitignored. Apart from
the input files listed under Setup, running the pipeline fills them.

This repo ships the discovery/scoring pipeline itself, not the PyMOL
visualization/browsing scripts or standalone reporting scripts used to
inspect results during the original research -- see `.gitignore`. The
pair-review web app used to collect the expert ratings is maintained as its
own project and is not included either; `ProLIF_v2/expert_filter_model_v2.json`
holds the fitted curation filter it produced.

## Layout

- `src/` -- shared utilities (RCSB/UniProt/MMseqs clients, bond/constants helpers)
- `scripts/` -- pipeline entry points and the step modules they import
- `ProLIF_v2/` -- the ProLIF-based discovery/scoring pipeline (the active
  implementation)
- `pocket_types/` -- pocket-geometry clustering and binding-site typing
- `isostere_pocket_crosstab/` -- precomputed inputs (reference-site list,
  phosphate-to-hit distances, motif clusters) read by `pocket_types/` and
  the curated DataWarrior export
- `docs/` -- methodology notes

One-off side investigations, benchmarks, data-repair and debugging scripts,
the superseded v1 protonation/discovery modules, generated data
packages, and the visualization/reporting tooling (`pymol_browsers/`,
`analysis/`, and a few individual PNG-rendering scripts) from the original
research process are intentionally not part of this repository (see
`.gitignore`) -- none of it is needed to run or reuse the pipeline above.
