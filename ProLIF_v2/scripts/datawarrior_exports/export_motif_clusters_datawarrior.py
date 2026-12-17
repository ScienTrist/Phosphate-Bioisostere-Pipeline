"""
DataWarrior export of cluster_isosteric_motifs.py's own output -- one row per
distinct consistent-SMARTS motif cluster (not one row per pair; see that
script for how pairs collapse into clusters), with the representative
structure idcode-encoded so it renders inline on open, same convention as
export_discovery_datawarrior.py / export_ifg_dataset_datawarrior.py.

Usage: python export_motif_clusters_datawarrior.py [--run-id ID] [--out path]
"""
import argparse
import csv
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROLIF_V2_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))  # one level deeper now: scripts/datawarrior_exports/
RESULTS_DIR = os.path.join(PROLIF_V2_ROOT, "results")

sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))  # ProLIF_v2/scripts/, for modules that stayed there
from smiles_to_idcode import IdcodeConverter  # noqa: E402

RUN_ID_DEFAULT = "3D_no_2.7_0.25_Xray_16_0.5_0.8_7.5_0.95_0.8_ionized7.4"

IDCODE_COLUMNS = {"SMILES"}
HEADER = [
    "Rank", "SMILES", "Multiplicity", "Instance_Count", "Distinct_Pair_Count", "N_SMILES_Variants",
    "Consistent_SMARTS", "Example_Ref_PDB", "Example_Hit_PDB", "Example_Mimic", "Example_Score",
]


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
        f.write("</column properties>\r\n")
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(data_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    parser.add_argument("--clusters-json", default=None,
                         help="override path to cluster_isosteric_motifs.py's output "
                              "(defaults to isosteric_motif_clusters_{run-id}.json)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    clusters_json = args.clusters_json or os.path.join(RESULTS_DIR, f"isosteric_motif_clusters_{args.run_id}.json")
    out_path = args.out or os.path.join(RESULTS_DIR, f"isosteric_motif_clusters_{args.run_id}.dwar")

    if not os.path.exists(clusters_json):
        print(f"Error: {clusters_json} not found. Run cluster_isosteric_motifs.py first.")
        sys.exit(1)

    with open(clusters_json, encoding="utf-8") as f:
        data = json.load(f)
    clusters = data["clusters"]
    print(f"Loaded {len(clusters)} motif clusters from {clusters_json}")

    idcode = IdcodeConverter()
    data_rows = []
    n_failed = 0
    for c in clusters:
        # Repeat the group SMILES Multiplicity times ("; " -> "." in
        # smiles_to_idcode.py) so e.g. a diacid cluster's picture visibly
        # shows two copies of the group side by side, not just a Multiplicity
        # number in a separate column.
        display_smiles = "; ".join([c["representative_smiles"]] * c["multiplicity"])
        smiles_idcode = idcode.smiles_to_idcode(display_smiles)
        if not smiles_idcode:
            n_failed += 1
        data_rows.append([
            c["rank"], smiles_idcode, c["multiplicity"], c["instance_count"], c["distinct_pair_count"],
            c["n_smiles_variants"], c["consistent_smarts"],
            c["example_ref_pdb"], c["example_hit_pdb"], c["example_mimic"], c["example_score"],
        ])

    write_dwar(out_path, HEADER, data_rows)

    print(f"{len(data_rows)} clusters written ({n_failed} failed to idcode-encode) -> {out_path}")
    print("Rows are already sorted by Rank (= descending instance count). Open by double-clicking "
          "the .dwar -- SMILES renders inline immediately, no import wizard.")


if __name__ == "__main__":
    main()
