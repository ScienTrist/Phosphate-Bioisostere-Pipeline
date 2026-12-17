"""
Full-pipeline data-accountability document: consolidates the per-stage
input/output/dropped-by-reason counts every step of the pipeline writes --
Steps 1-6 (ligand detection through TM-align, each instrumented to write its
own small {step}_summary_{run_id}.json into results/) plus Steps 7-8's
existing discovery_run_summary_{run_id}.json / isosteric_motif_clusters_
{run_id}.json -- together with every step's own failure log (a per-item CSV
written via write_failure_log, src/utils.py) into ONE human-readable text
report plus ONE machine-readable JSON mirror.

Reads only existing files -- does not touch the pipeline itself. A step
whose summary file is missing (never run for this run_id, or skipped by a
resumed invocation that reused an earlier cached result) is reported as
"NOT FOUND / skipped" rather than silently omitted, so a resumed run's
report still shows the full nine-step shape.

Usage: python build_run_report.py [--run-id ID] [--out path]
"""
import argparse
import csv
import json
import os
import time
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROLIF_V2_ROOT = os.path.dirname(SCRIPT_DIR)
PROJECT_ROOT = os.path.dirname(PROLIF_V2_ROOT)
DISCOVERY_DIR = os.path.join(PROJECT_ROOT, "results", "motif_analysis")
RESULTS_DIR = os.path.join(PROLIF_V2_ROOT, "results")
PIPELINE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")  # Steps 1-6 write here

RUN_ID_DEFAULT = "3D_no_2.7_0.25_Xray_16_0.5_0.8_7.5_0.95_0.8"

# Must match discover_candidates.MIN_SCORE -- duplicated as a literal rather
# than imported so this report script keeps its own light dependency footprint
# (no RDKit/ProLIF import chain just to read a float constant).
MIN_SCORE_DISPLAY = "0.1"


def _pct(n, total):
    return f"{100 * n / total:.1f}%" if total else "n/a"


def _fmt(n):
    return f"{n:,}" if isinstance(n, int) else str(n)


def _load_json_or_none(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_failure_csv(path, top_n=15):
    """Returns (total_count, [(phase, reason_prefix, count), ...] top_n by
    count) from a write_failure_log-produced .csv sibling, or (0, []) if the
    file doesn't exist (no failures were ever logged for that step)."""
    if not os.path.exists(path):
        return 0, []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_reason = Counter((r["phase"], r["reason"][:80]) for r in rows)
    return len(rows), by_reason.most_common(top_n)


def _reason_lines(top_reasons, indent="    "):
    if not top_reasons:
        return [f"{indent}(no failures logged)"]
    return [f"{indent}[{count:5d}] {phase:26} {reason}" for (phase, reason), count in top_reasons]


def _render_counts(lines, counts, indent="    "):
    """Recursively renders a (possibly nested) stage_counts dict -- Step 4's
    own counts nest one sub-dict per internal sub-stage (sequence_lookup,
    clustering, search, quality_filter), everything else is flat. Numbers
    get comma-formatted; nested dicts get their key as a sub-header."""
    for key, value in counts.items():
        if isinstance(value, dict):
            lines.append(f"{indent}{key}:")
            _render_counts(lines, value, indent + "  ")
        else:
            lines.append(f"{indent}{key}: {_fmt(value)}")


def _generic_step_section(lines, title, summary_path, failures_csv_path, step_json=None):
    """Shared renderer for Steps 1-6 (simple counts + failure log), and the
    building block the JSON mirror's per-step entries reuse too."""
    lines.append("")
    lines.append(title)
    lines.append("-" * 78)
    summary = step_json if step_json is not None else _load_json_or_none(summary_path)
    if summary is None:
        lines.append(f"  NOT FOUND / skipped this invocation: {os.path.basename(summary_path)}")
        lines.append("  (either not yet run for this run_id, or this invocation resumed from")
        lines.append("   an earlier cached result and didn't re-run this step.)")
        return None
    _render_counts(lines, summary.get("counts", {}))
    n_failures, top = _read_failure_csv(failures_csv_path)
    if n_failures or os.path.exists(failures_csv_path):
        lines.append("")
        lines.append(f"  Top failure reasons -- {n_failures} total logged "
                      f"(full listing: {os.path.basename(failures_csv_path)})")
        lines.extend(_reason_lines(top))
    return summary


def _first_present(d, *keys, default=0):
    for k in keys:
        if k in d:
            return d[k]
    return default


def build_report(run_id, out_path=None):
    out_path = out_path or os.path.join(PIPELINE_RESULTS_DIR, f"full_pipeline_report_{run_id}.txt")
    json_out_path = os.path.splitext(out_path)[0] + ".json"

    lines = []
    lines.append("=" * 78)
    lines.append(f"Full pipeline data-accountability report -- run_id={run_id}")
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 78)

    json_report = {"run_id": run_id, "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}

    # ---- Steps 1-6: generic counts + failure log sections ----
    step_specs = [
        ("step1", "STEP 1: Ligand detection (ligand_detection_2D.py / ligand_detection_3D.py)",
         "step1_ligand_detection_summary", "step1_ligand_detection_failures"),
        ("step2", "STEP 2: RCSB query + quality filter (rcsb_search.py)",
         "step2_rcsb_query_summary", "step2_rcsb_query_failures"),
        ("step3", "STEP 3: UniProt grouping (uniprot_mapping.py)",
         "step3_uniprot_grouping_summary", "step3_uniprot_grouping_failures"),
        ("step4", "STEP 4: MMseqs2 homology enrichment (blast_enrichment.py)",
         "step4_homology_enrichment_summary", "step4_homology_enrichment_failures"),
        ("step5", "STEP 5: PDB structure download (pdb_downloader.py)",
         "step5_download_summary", "step5_download_failures"),
        ("step6", "STEP 6: TM-align structural alignment (tmalign_handler.py)",
         "step6_tmalign_summary", "step6_tmalign_failures"),
    ]
    for key, title, summary_stem, failures_stem in step_specs:
        summary_path = os.path.join(PIPELINE_RESULTS_DIR, f"{summary_stem}_{run_id}.json")
        failures_csv = os.path.join(PIPELINE_RESULTS_DIR, f"{failures_stem}_{run_id}.csv")
        summary = _generic_step_section(lines, title, summary_path, failures_csv)
        n_failures, _ = _read_failure_csv(failures_csv)
        json_report["steps"][key] = {
            "ran": summary is not None,
            "counts": (summary or {}).get("counts", {}),
            "n_failures_logged": n_failures,
        }

    # ---- Step 7: discovery (kept in its original, more detailed form) ----
    summary_path = os.path.join(DISCOVERY_DIR, f"discovery_run_summary_{run_id}.json")
    ifg_path = os.path.join(RESULTS_DIR, f"isosteric_motif_clusters_{run_id}.json")
    discovery_failures_csv = os.path.join(DISCOVERY_DIR, f"discovery_failures_{run_id}.csv")
    ifg_failures_csv = os.path.join(DISCOVERY_DIR, f"ifg_clustering_failures_{run_id}.csv")

    lines.append("")
    lines.append("STEP 7: ProLIF discovery (discover_candidates.py)")
    lines.append("-" * 78)
    step7_json = {"ran": False}
    if not os.path.exists(summary_path):
        lines.append(f"  NOT FOUND: {summary_path}")
        lines.append("  (Step 7 hasn't been run for this run_id yet, or used an older")
        lines.append("   discover_candidates.py that predates per-stage summaries.)")
    else:
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        stages = summary["stages"]
        step7_json = {"ran": True, "stages": stages}

        tlb = stages.get("task_list_build", {})
        lines.append("  Task list build")
        lines.append(f"    Reference structures with TM-align hits >= threshold: {tlb.get('reference_structures_with_tm_hits', 'n/a')}")
        lines.append(f"    Reference sites found (after site clustering):        {tlb.get('reference_sites_found', 'n/a')}")

        if "phase0a_reference_protonation" in stages:
            s = stages["phase0a_reference_protonation"]
            lines.append("")
            lines.append("  Phase 0a: reference protein protonation")
            lines.append(f"    {s['in']} in -> {s['ok']} ok, {s['failed']} failed ({_pct(s['failed'], s['in'])} failed)")

        if "phase0b_reference_screening" in stages:
            s = stages["phase0b_reference_screening"]
            lines.append("")
            lines.append("  Phase 0b: reference site screening (min_ref_bits filter)")
            lines.append(f"    {s['in']} in -> {s['kept']} kept, {s['dropped_low_signal']} dropped for low signal, "
                          f"{s['errored']} errored")
            lines.append(f"    ({_pct(s['dropped_low_signal'], s['in'])} dropped, {_pct(s['errored'], s['in'])} errored)")

        if "phase1_protonation" in stages:
            s = stages["phase1_protonation"]
            lines.append("")
            lines.append("  Phase 1: protein protonation (dedup reference+hit)")
            lines.append(f"    {s['in']} in -> {s['ok']} ok, {s['failed']} failed ({_pct(s['failed'], s['in'])} failed)")

        if "phase2_eligibility_filter" in stages:
            s = stages["phase2_eligibility_filter"]
            n_hits = s.get("n_hits_scored", 0)
            n_elig = s.get("n_eligible_candidates", 0)
            n_zero = s.get("n_hits_zero_candidates", 0)
            avg = f"{n_elig / n_hits:.1f}" if n_hits else "n/a"
            lines.append("")
            lines.append("  Phase 2: candidate eligibility filter (find_eligible_candidates,")
            lines.append("           the 10A/2.5A geometric pre-filter -- see its own docstring)")
            lines.append(f"    {n_hits} hits evaluated -> {n_elig} eligible candidates found total (avg {avg} per hit)")
            lines.append(f"    {n_zero} hits had zero eligible candidates ({_pct(n_zero, n_hits)})")

            # Per-criterion residue-level breakdown, in the exact order the
            # filter checks them (see find_eligible_candidates' docstring) --
            # only present on runs newer than this feature (older
            # discovery_run_summary_*.json files won't have these rej_* keys).
            rej_order = [
                ("rej_has_own_P", "1. residue has its own phosphorus atom"),
                ("rej_is_amino_acid", "2. is a standard amino acid"),
                ("rej_in_ignore_list", "3. in IGNORE_LIGANDS/STANDARD_AA"),
                ("rej_too_far_from_ref_ligand", "4. no atom within 10A of the reference ligand"),
                ("rej_duplicate_symmetric_copy", "   (dupe) lost to a closer symmetric copy"),
            ]
            if any(k in s for k, _ in rej_order):
                total_examined = sum(s.get(k, 0) for k, _ in rej_order) + s.get("eligible", n_elig)
                lines.append("")
                lines.append(f"    Per-criterion residue outcomes ({total_examined} residues examined, in filter order):")
                for key2, label in rej_order:
                    n = s.get(key2, 0)
                    lines.append(f"      {n:6d}  ({_pct(n, total_examined):>5})  {label}")
                n_eligible_final = s.get("eligible", n_elig)
                lines.append(f"      {n_eligible_final:6d}  ({_pct(n_eligible_final, total_examined):>5})  eligible (survived every check)")

        if "phase2_scoring" in stages:
            s = stages["phase2_scoring"]
            in_n = s["pairings_attempted"]
            lines.append("")
            lines.append("  Phase 2: scoring")
            lines.append(f"    {s['reference_sites']} reference sites, {in_n} (ref_site, hit) pairings attempted")
            lines.append(f"    -> {s['assignments_produced']} winning assignments produced, "
                          f"{s['failed']} pairings/candidates failed along the way ({_pct(s['failed'], in_n)})")

            # MIN_SCORE gate tally (see score_hit_against_ref_site's
            # threshold_counts docstring) -- only present on runs newer than
            # this feature (older discovery_run_summary_*.json files won't
            # have these keys). Without this, the drop from "pairings that
            # produced a usable comparison" down to "winning assignments" has
            # no visible cause in this report at all: the MIN_SCORE=0.1
            # branch is a bare `continue`, never a logged failure, since a
            # non-match is an expected outcome of a discovery search, not an
            # error.
            if "n_scores_computed" in s:
                n_scored = s["n_scores_computed"]
                n_zero = s.get("n_zero_overlap", 0)
                n_sub = s.get("n_subthreshold", 0)
                n_above = s.get("n_above_threshold", 0)
                lines.append("")
                lines.append(f"    Per (candidate, reference phosphate group) score ({_fmt(n_scored)} scores computed):")
                lines.append(f"      {n_zero:>8}  ({_pct(n_zero, n_scored):>5})  zero overlap (score = 0)")
                lines.append(f"      {n_sub:>8}  ({_pct(n_sub, n_scored):>5})  0 < score <= {MIN_SCORE_DISPLAY} (silently discarded, not logged as a failure)")
                lines.append(f"      {n_above:>8}  ({_pct(n_above, n_scored):>5})  score > {MIN_SCORE_DISPLAY} (enters greedy assignment)")

        n_disc_failures, top_disc = _read_failure_csv(discovery_failures_csv)
        lines.append("")
        lines.append(f"  Top failure reasons, Step 7 -- {n_disc_failures} total logged "
                      f"(full listing: {os.path.basename(discovery_failures_csv)})")
        lines.extend(_reason_lines(top_disc))
        step7_json["n_failures_logged"] = n_disc_failures
    json_report["steps"]["step7"] = step7_json

    # ---- Step 8: IFG clustering ----
    lines.append("")
    lines.append("STEP 8: IFG clustering (cluster_isosteric_motifs.py)")
    lines.append("-" * 78)
    step8_json = {"ran": False}
    if not os.path.exists(ifg_path):
        lines.append(f"  NOT FOUND: {ifg_path}")
        lines.append("  (Step 8 hasn't been run for this run_id yet.)")
    else:
        with open(ifg_path, encoding="utf-8") as f:
            ifg = json.load(f)
        total = ifg.get("total_assignments", 0)
        n_ok = ifg.get("n_ok", 0)
        n_fail = ifg.get("n_fail", total - n_ok)
        lines.append(f"  {total} assignments in -> {n_ok} contributed >=1 functional-group instance, "
                      f"{n_fail} failed ({_pct(n_fail, total)})")
        lines.append(f"  {ifg.get('n_instances', 'n/a')} total instances -> {ifg.get('n_clusters', 'n/a')} "
                      f"distinct consistent-SMARTS clusters")

        n_ifg_failures, top_ifg = _read_failure_csv(ifg_failures_csv)
        lines.append("")
        lines.append(f"  Top failure reasons, Step 8 -- {n_ifg_failures} total logged "
                      f"(full listing: {os.path.basename(ifg_failures_csv)})")
        lines.extend(_reason_lines(top_ifg))
        step8_json = {"ran": True, "total_assignments": total, "n_ok": n_ok, "n_fail": n_fail,
                       "n_instances": ifg.get("n_instances"), "n_clusters": ifg.get("n_clusters"),
                       "n_failures_logged": n_ifg_failures}
    json_report["steps"]["step8"] = step8_json

    # ---- Top-of-funnel summary: the single "kept" number from each step ----
    funnel = []
    s1 = json_report["steps"]["step1"]["counts"]
    if s1:
        funnel.append(("Step 1  Phosphate-containing ligand types", _first_present(s1, "kept", "union_kept")))
    s2 = json_report["steps"]["step2"]["counts"]
    if s2:
        funnel.append(("Step 2  PDB structures (ligand + quality filters)", s2.get("kept", "n/a")))
    s3 = json_report["steps"]["step3"]["counts"]
    if s3:
        funnel.append(("Step 3  PDB structures with a UniProt mapping", s3.get("kept_mapped", "n/a")))
    s4 = json_report["steps"]["step4"]["counts"]
    if s4:
        final_homologs = s4.get("final_homolog_pdb_count", "n/a")
        funnel.append(("Step 4  Homolog PDB structures found", final_homologs))
    s5 = json_report["steps"]["step5"]["counts"]
    if s5:
        funnel.append(("Step 5  Structure files downloaded or cached", s5.get("downloaded", 0) + s5.get("cached", 0)))
    s6 = json_report["steps"]["step6"]["counts"]
    if s6 and isinstance(s6.get("outcomes"), dict):
        funnel.append(("Step 6  Successful TM-align alignments", s6["outcomes"].get("success", 0)))
    step7_stages = json_report["steps"]["step7"].get("stages", {})
    if "phase2_eligibility_filter" in step7_stages:
        funnel.append(("Step 7  Eligible candidate residues found", step7_stages["phase2_eligibility_filter"].get("n_eligible_candidates", "n/a")))
    if "phase2_scoring" in step7_stages:
        funnel.append(("Step 7  Winning (ref, hit) assignments", step7_stages["phase2_scoring"].get("assignments_produced", "n/a")))
    if json_report["steps"]["step8"].get("ran"):
        funnel.append(("Step 8  Distinct isosteric SMARTS clusters", json_report["steps"]["step8"].get("n_clusters", "n/a")))

    if funnel:
        funnel_lines = [""]
        funnel_lines.append("TOP-OF-FUNNEL SUMMARY (one number per step, see detail sections above for drops/reasons)")
        funnel_lines.append("-" * 78)
        for label, n in funnel:
            funnel_lines.append(f"  {label:<48} {_fmt(n)}")
        lines = lines[:4] + funnel_lines + lines[4:]
        json_report["funnel"] = [{"label": label, "value": n} for label, n in funnel]

    lines.append("")
    lines.append("=" * 78)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(json_report, f, indent=2)

    report_text = "\n".join(lines)
    print(report_text)
    print(f"\nWrote {out_path}")
    print(f"Wrote {json_out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    build_report(args.run_id, out_path=args.out)


if __name__ == "__main__":
    main()
