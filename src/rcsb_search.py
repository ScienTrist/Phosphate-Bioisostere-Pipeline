from rcsbapi.search import AttributeQuery


def _ordered_quality_filters(min_res, max_r_free, method):
    """Returns [(label, AttributeQuery), ...] in a fixed order (method,
    resolution, rfree -- cheapest/most structural first, same "checked in a
    fixed order" convention discover_candidates.find_eligible_candidates
    uses), so callers can AND them in one at a time and attribute each
    dropped ID to the FIRST filter it failed, rather than only knowing the
    combined pass/fail outcome. rfree only applies to X-RAY entries, same
    as the original single-combined-query logic."""
    filters = []
    if method == "X-RAY DIFFRACTION":
        filters.append(("method", AttributeQuery(attribute="exptl.method", operator="exact_match", value="X-RAY DIFFRACTION")))
    if min_res is not None:
        filters.append(("resolution", AttributeQuery(attribute="rcsb_entry_info.resolution_combined", operator="less_or_equal", value=min_res)))
    if max_r_free is not None and method == "X-RAY DIFFRACTION":
        filters.append(("rfree", AttributeQuery(attribute="refine.ls_R_factor_R_free", operator="less_or_equal", value=max_r_free)))
    return filters


def query_rcsb(phosphate_ligands, min_res=2.7, max_r_free=0.25, method="X-RAY DIFFRACTION", mode="all",
                stage_counts=None, failures=None):
    """
    Queries the RCSB database for PDB entries matching experimental criteria.
    Modes:
    - "all": Any phosphate-containing ligand.
    - "only_po4": Contains simple phosphates (PO4, PI, or 2HP) and NO other phosphate ligands.
    - "no_po4": Contains other phosphate ligands (this effectively excludes structures that ONLY contain PO4, PI, or 2HP).
    """
    ordered_filters = _ordered_quality_filters(min_res, max_r_free, method)
    q_quality = ordered_filters[0][1]
    for _, q in ordered_filters[1:]:
        q_quality = (q_quality & q)

    # Define simple phosphates that we might want to exclude/isolate
    simple_phosphates = ["PO4", "PI", "2HP"]
    other_phosphate_ligands = [l for l in phosphate_ligands if l not in simple_phosphates]

    if mode == "only_po4":
        # Check if at least one of the simple phosphates is in our initial list
        available_simple = [sp for sp in simple_phosphates if sp in phosphate_ligands]
        if not available_simple:
            if stage_counts is not None:
                stage_counts["ligand_only"] = 0
                stage_counts["kept"] = 0
            return []
            
        # Match structures having at least one of the simple phosphates
        q_has_simple = AttributeQuery(
            attribute="rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id",
            operator="in",
            value=available_simple
        )
        
        # AND NOT having any other (more complex) phosphate ligands
        q_ligand = (
            q_has_simple &
            ~AttributeQuery(attribute="rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id", operator="in", value=other_phosphate_ligands)
        )
    elif mode == "no_po4":
        # Includes anything that has at least one of the OTHER phosphate ligands.
        # This effectively excludes structures that ONLY contain simple phosphates (PO4/PI).
        q_ligand = AttributeQuery(
            attribute="rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id",
            operator="in",
            value=other_phosphate_ligands
        )
    else: # Default: all phosphate ligands
        q_ligand = AttributeQuery(
            attribute="rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id",
            operator="in",
            value=list(phosphate_ligands)
        )

    # Combining quality filters with ligand criteria
    query = (q_quality & q_ligand)

    # Execute the query and return the result
    final_results = list(query())

    if stage_counts is not None:
        # Incremental audit: AND the ligand criterion with ordered_filters one
        # at a time (method, then resolution, then rfree) so each dropped PDB
        # can be attributed to the FIRST quality filter it failed, rather than
        # only knowing the combined pass/fail outcome. Costs one extra RCSB
        # query per quality filter (typically 2-3) -- only paid when a caller
        # actually wants the breakdown.
        prev_ids = set(list((q_ligand)()))
        stage_counts["ligand_only"] = len(prev_ids)
        running_q = q_ligand
        for label, q in ordered_filters:
            running_q = running_q & q
            cur_ids = set(list((running_q)()))
            dropped = prev_ids - cur_ids
            stage_counts[f"dropped_by_{label}"] = len(dropped)
            if failures is not None:
                for pdb_id in dropped:
                    failures.append({"phase": "step2_rcsb_query", "site": pdb_id,
                                      "reason": f"failed {label} filter"})
            prev_ids = cur_ids
        stage_counts["kept"] = len(final_results)

    return final_results

def filter_by_quality(high_quality_phosphate_pdb_codes, min_res=2.7, max_r_free=0.25, method="X-RAY DIFFRACTION",
                       stage_counts=None, failures=None, phase_label="step2_rcsb_quality"):
    """
    Filters a list of PDB IDs to keep only those that meet the quality criteria.
    Batched into groups of 500 for API stability and progress tracking.

    phase_label: tags failures with which pipeline step called this (Step 2's
    own initial PDB quality check vs. Step 4's homolog quality check reuse
    the same function but should be distinguishable in the accountability
    report).
    """
    if not high_quality_phosphate_pdb_codes:
        return []

    unique_ids = list(set(high_quality_phosphate_pdb_codes))
    total = len(unique_ids)
    batch_size = 500
    filtered_results = []
    ordered_filters = _ordered_quality_filters(min_res, max_r_free, method)
    drop_totals = {label: 0 for label, _ in ordered_filters}
    not_found_total = 0

    print(f"  Validating quality for {total} candidate structures...")

    for i in range(0, total, batch_size):
        batch = unique_ids[i:i + batch_size]
        q_id = AttributeQuery(attribute="rcsb_entry_container_identifiers.entry_id", operator="in", value=batch)

        query = q_id
        for _, q in ordered_filters:
            query = (query & q)

        try:
            results = list(query())
            filtered_results.extend(results)
        except Exception as e:
            print(f"    Error filtering batch {i//batch_size + 1}: {e}")
            continue

        print(f"    [Filtered {min(i + batch_size, total)}/{total} structures... Found {len(filtered_results)} high-quality matches]")

        if stage_counts is not None:
            # Incremental audit for THIS batch only (id filter alone, then +
            # each quality filter in turn) -- same per-filter attribution
            # convention query_rcsb's own audit uses, costing one extra RCSB
            # query per quality filter per batch.
            try:
                prev_ids = set(list((q_id)()))
            except Exception:
                prev_ids = set(batch)
            not_found_total += len(set(batch) - prev_ids)
            running_q = q_id
            for label, q in ordered_filters:
                running_q = running_q & q
                try:
                    cur_ids = set(list((running_q)()))
                except Exception:
                    cur_ids = prev_ids
                dropped = prev_ids - cur_ids
                drop_totals[label] += len(dropped)
                if failures is not None:
                    for pdb_id in dropped:
                        failures.append({"phase": phase_label, "site": pdb_id,
                                          "reason": f"failed {label} filter"})
                prev_ids = cur_ids

    if stage_counts is not None:
        stage_counts["in"] = total
        stage_counts["dropped_not_found_in_rcsb"] = not_found_total
        for label, n in drop_totals.items():
            stage_counts[f"dropped_by_{label}"] = n
        stage_counts["kept"] = len(filtered_results)

    return filtered_results

