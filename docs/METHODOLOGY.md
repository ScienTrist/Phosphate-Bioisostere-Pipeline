# Phosphate Isostere Discovery Workflow

> **Note:** this describes the pipeline's methodology and default parameters.
> It may predate the final `_protonfix` run's exact settings -- check against
> the actual run config before citing specific numbers from it.

This document outlines the end-to-end pipeline for identifying and ranking functional phosphate isosteres.

## 1. Structure Selection & Quality Control
*   **Initial Pool:** All structures in the PDB.
*   **Quality Filters (Global):** 
    *   **Resolution:** < 2.7 Å
    *   **R-free:** < 0.25
    *   **Experimental Method:** X-ray Diffraction only
*   **Ligand Filter:** 
    *   Identification of structures containing phosphate-like groups using 2D SMARTS matching (`P(~O)(~O)(~O)~O`).
    *   **Query Mode:** "no_po4" (Excludes structures containing *only* simple PO4/PI).

## 2. Reference Set Deduplication
*   **MMseqs2 Clustering:** Groups reference structures at **95% sequence identity**.
*   **Representative Selection:** The largest structure (most amino acids) in each cluster is chosen as the **Cluster Representative**.

## 3. Homolog Enrichment
*   **MMseqs2 Search:** 
    *   **E-value Cutoff:** 1e-16
    *   **Search Identity:** ≥ 0.5 (50%)
    *   **Search Coverage:** ≥ 0.8 (80%)
    *   **Sensitivity:** 7.5
*   **Selection:** Identification of homologs that contain non-phosphate ligands (potential isosteres) in the corresponding binding site.

## 4. Superimposition & Extraction
*   **Alignment:** TM-align superimposition.
*   **Extraction Criteria:** 
    *   **TM-score:** > 0.7
    *   **Extraction Radius:** 10 Å "bubble" around the phosphate ligand.
*   **Subunit Deduplication:** For multimers, only one representative chain is extracted for chains with **≥ 95% sequence identity**.

## 5. PLIF Analysis (Protein-Ligand Interaction Fingerprints)
*   **Spatial Matching:** Comparison of 3D interaction maps (Salt Bridges, H-Bonds, Metal Coordination) between Reference and Hit.
*   **Interaction Distance Cutoffs:**
    *   **Salt Bridge:** 4.0 Å
    *   **H-Bond:** 3.5 Å
    *   **Metal Coord:** 2.8 Å
*   **Spatial Proximity:** Interactions are matched if they are within **1.5 Å** of each other.
*   **Site Deduplication:** Within each hit environment, only the **highest-scoring mimic** of a specific ligand type is recorded.

## 6. Interaction Density Classification
*   **Density Metric:** Each reference site is classified based on the number of protein-ligand interactions at the phosphate.
*   **Cutoff:** 
    *   **High Density (≥ 6):** Complex, highly coordinated sites.
    *   **Low Density (< 6):** Simple or partially exposed sites.
*   **Purpose:** Prioritizes mimics that prove effective in challenging, interaction-rich pockets.

## 7. Ranking & Analysis
*   **Ranking Logic:** Mimics are ranked primarily by the number of unique **High-Density** sites successfully mimicked, followed by average PLIF score.
*   **Visualization:** Data exported to `isostere_datawarrior.txt` (Minimal filters: PLIF ≥ 0.0, RMSD ≤ 99.0) for interactive exploration.

---
*Last Updated: June 17, 2026*
