"""
v2 of discover_candidates.py. Reruns Step 7 discovery/scoring against the
_v2 ligand-protonation and pocket caches instead of the original, shared
ones; eligibility rules, scoring formula, and greedy assignment are
unchanged.

Imports protonate_ligand_v2/extract_pockets_v2 in place of their v1
counterparts. run_prolif.py itself is reused unmodified, so its POCKETS_DIR
module constant still defaults to the original data/pockets/ -- patching it
in the parent process isn't enough, since Windows' spawn-based
multiprocessing re-imports run_prolif.py fresh (with its original default)
in every worker. `_init_worker` takes a `pockets_dir` argument and
re-assigns `run_prolif.POCKETS_DIR` inside each freshly-spawned worker
(the same pattern already used for `plip_common.set_tmalign_json`), since
every actual pocket read happens inside a worker.
"""
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool

import gemmi

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROLIF_V2_ROOT = os.path.dirname(SCRIPT_DIR)
PROJECT_ROOT = os.path.dirname(PROLIF_V2_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "plip_isostere"))

from constants import STANDARD_AA, IGNORE_LIGANDS  # noqa: E402
from utils import fmt_eta, write_failure_log  # noqa: E402
import batch_motif_extraction as bme  # noqa: E402
import common as plip_common  # noqa: E402
import protonate_protein  # noqa: E402
import protonate_ligand_v2 as protonate_ligand  # noqa: E402
import extract_pockets_v2 as extract_pockets  # noqa: E402
import fetch_ligand_smiles  # noqa: E402
import run_prolif  # noqa: E402

SMILES_CACHE_PATH = os.path.join(PROLIF_V2_ROOT, "ligand_smiles.json")
PROTEIN_PROTONATED_DIR = os.path.join(PROLIF_V2_ROOT, "data", "protein_protonated")  # unchanged
MAIN_STRUCT_DIRS = [
    os.path.join(PROJECT_ROOT, "data", "structures", "references"),
    os.path.join(PROJECT_ROOT, "data", "structures", "hits"),
]  # unchanged -- raw structure cache, not a protonation output, same for v1 and v2
POCKETS_V2_DIR = os.path.join(PROLIF_V2_ROOT, "data", "pockets_v2")

run_prolif.POCKETS_DIR = POCKETS_V2_DIR  # belt-and-suspenders; see _init_worker for the patch that actually matters

TASK_TIMEOUT = 300       # seconds -- minimum per-reference-site timeout floor (see
                         # SECONDS_PER_HIT below for the actual, hit-count-scaled budget).
                         # A worker stuck on a pathological site is sacrificed rather than
                         # left to block indefinitely: ProcessPoolExecutor can't kill a
                         # single worker without killing the whole pool, and a worker dying
                         # mid-task raises BrokenProcessPool for every pending future -- so
                         # the pool is recreated rather than the timed-out site resubmitted.
SECONDS_PER_HIT = 1.5    # per-site timeout = max(TASK_TIMEOUT, n_hits * SECONDS_PER_HIT),
                         # capped at MAX_TASK_TIMEOUT. A flat per-site timeout punishes a
                         # reference with a large valid hit count (scoring time scales with
                         # hit count) exactly as hard as one with a single pathological hit.
MAX_TASK_TIMEOUT = 3600  # seconds -- upper cap regardless of hit count, so a reference
                         # with an enormous hit count still can't hang forever.
POLL_INTERVAL = 20       # seconds between liveness checks while a pool's futures are pending
CHECKPOINT_EVERY = 150   # sites -- periodic partial-results flush so an interrupted run
                         # (terminal closed, machine sleeps) loses minutes of Phase 2
                         # progress rather than the entire run (output was previously only
                         # ever written once, at the very end).

CANDIDATE_RADIUS = 10.0
MIN_SCORE = 0.1
FINGERPRINT_WORKERS = os.cpu_count() or 4  # use all logical CPUs -- each worker's RSS is
                                            # small enough that there's no memory-pressure
                                            # reason to under-use the available cores


# ── geometry / eligibility (unchanged) ──

def transform_structure_inplace(st, t, u):
    for model in st:
        for chain in model:
            for res in chain:
                for atom in res:
                    p = atom.pos
                    atom.pos = gemmi.Position(
                        u[0][0] * p.x + u[0][1] * p.y + u[0][2] * p.z + t[0],
                        u[1][0] * p.x + u[1][1] * p.y + u[1][2] * p.z + t[1],
                        u[2][0] * p.x + u[2][1] * p.y + u[2][2] * p.z + t[2],
                    )


def find_eligible_candidates(hit_path, transformation, ref_lig_atoms, rejection_counts=None):
    def _tally(key):
        if rejection_counts is not None:
            rejection_counts[key] = rejection_counts.get(key, 0) + 1

    st_native = gemmi.read_structure(hit_path)
    st_aligned = gemmi.read_structure(hit_path)
    t, u = transformation
    transform_structure_inplace(st_aligned, t, u)

    ref_lig_pos = [a.pos for a in ref_lig_atoms]

    by_key = {}
    for chain_native, chain_aligned in zip(st_native[0], st_aligned[0]):
        for res_native, res_aligned in zip(chain_native, chain_aligned):
            if any(a.element.name == "P" for a in res_aligned):
                _tally("rej_has_own_P")
                continue
            if gemmi.find_tabulated_residue(res_aligned.name).is_amino_acid():
                _tally("rej_is_amino_acid")
                continue
            if res_aligned.name in IGNORE_LIGANDS or res_aligned.name in STANDARD_AA:
                _tally("rej_in_ignore_list")
                continue
            dists = [a.pos.dist(rp) for a in res_aligned for rp in ref_lig_pos]
            if not dists or min(dists) > CANDIDATE_RADIUS:
                _tally("rej_too_far_from_ref_ligand")
                continue
            key = (res_aligned.name, res_aligned.seqid.num)
            d = min(dists)
            if key in by_key and d >= by_key[key][0]:
                _tally("rej_duplicate_symmetric_copy")
                continue
            if key in by_key:
                _tally("rej_duplicate_symmetric_copy")
            by_key[key] = (d, chain_native.name, res_native)

    if rejection_counts is not None:
        rejection_counts["eligible"] = rejection_counts.get("eligible", 0) + len(by_key)
    return [(chain, res) for _, chain, res in by_key.values()]


# ── SMILES cache (unchanged) ──

def _ensure_smiles(resname, smiles_cache):
    if resname in smiles_cache:
        return
    try:
        smiles_cache[resname] = fetch_ligand_smiles.fetch_smiles(resname)
    except Exception:
        return
    try:
        _persist_smiles_entry(resname, smiles_cache[resname])
    except Exception:
        pass


def _persist_smiles_entry(resname, smiles):
    on_disk = {}
    if os.path.exists(SMILES_CACHE_PATH):
        with open(SMILES_CACHE_PATH) as f:
            on_disk = json.load(f)
    on_disk[resname] = smiles
    tmp_path = f"{SMILES_CACHE_PATH}.tmp.{os.getpid()}"
    with open(tmp_path, "w") as f:
        json.dump(on_disk, f, indent=2, sort_keys=True)
    os.replace(tmp_path, SMILES_CACHE_PATH)


# ── per-site preparation (unchanged logic -- protonate_ligand/extract_pockets
# names now resolve to the _v2 modules imported above) ──

def build_ref_site_dict(ref_id, cluster):
    best_lig, best_chain = cluster[0]
    return {
        "site_id": f"ref_{ref_id}_{best_lig.name}_{best_lig.seqid.num}",
        "role": "reference", "pdb_id": ref_id, "chain": best_chain,
        "lig_resname": best_lig.name, "lig_resnum": str(best_lig.seqid.num),
        "paired_with": "",
    }


def prepare_reference_site(ref_site, fp, pif, smiles_cache):
    _ensure_smiles(ref_site["lig_resname"], smiles_cache)
    outcome, msg, *_ = (*protonate_ligand.protonate_ligand(ref_site, smiles_cache, search_dirs=MAIN_STRUCT_DIRS), None)
    if outcome == "failed":
        return None, f"ligand protonation failed: {msg}"
    if not extract_pockets.extract_pocket(ref_site):
        return None, "pocket extraction failed"
    import run_prolif as rp
    ifp, err, groups = rp.run_site_scoped(ref_site, fp, pif)
    if groups is None:
        return None, err or "no phosphate groups on reference ligand"
    return groups, None


NOVDW_EXCLUDED_INTERACTIONS = {"VdWContact"}


def _drop_vdw_only_bits(bits):
    return {b for b in bits if b[1] not in NOVDW_EXCLUDED_INTERACTIONS}


def ref_busiest_group_novdw_bits(ref_groups_ifp):
    import run_prolif as rp
    best_n = 0
    for ifp in ref_groups_ifp.values():
        bits = _drop_vdw_only_bits(rp.flatten_canon_bits(rp.canonicalize_ifp_for_alignment(ifp)))
        best_n = max(best_n, len(bits))
    return best_n


def prepare_candidate_site(chain, res, hit_id, ref_id, smiles_cache):
    site = {
        "site_id": f"hit_{hit_id}_{res.name}_{res.seqid.num}",
        "role": "hit", "pdb_id": hit_id, "chain": chain,
        "lig_resname": res.name, "lig_resnum": str(res.seqid.num),
        "paired_with": ref_id,
    }
    _ensure_smiles(res.name, smiles_cache)
    outcome, msg, *_ = (*protonate_ligand.protonate_ligand(site, smiles_cache, search_dirs=MAIN_STRUCT_DIRS), None)
    if outcome == "failed":
        return site, False
    return site, extract_pockets.extract_pocket(site)


# ── scoring (unchanged) ──

def score_hit_against_ref_site(ref_site, ref_groups_ifp, hit_id, transformation,
                                ref_lig_atoms, ref_ca, fp, pif, smiles_cache, failures, hit_ifps_out,
                                eligibility_counts=None, threshold_counts=None):
    import run_prolif as rp

    site_tag = f"{ref_site['site_id']} vs {hit_id}"
    hit_path = bme.find_structure_file(hit_id, PROJECT_ROOT)
    if hit_path is None:
        failures.append({"phase": "phase2_pairing", "site": site_tag, "reason": "hit structure file not found"})
        return []
    candidates = find_eligible_candidates(hit_path, transformation, ref_lig_atoms,
                                           rejection_counts=eligibility_counts)
    if eligibility_counts is not None:
        eligibility_counts["n_hits_scored"] = eligibility_counts.get("n_hits_scored", 0) + 1
        eligibility_counts["n_eligible_candidates"] = eligibility_counts.get("n_eligible_candidates", 0) + len(candidates)
        if not candidates:
            eligibility_counts["n_hits_zero_candidates"] = eligibility_counts.get("n_hits_zero_candidates", 0) + 1

    cand_p_scores = {}
    for chain, res in candidates:
        cand_tag = f"{site_tag} :: {res.name}{res.seqid.num}/{chain}"
        try:
            cand_site, ok = prepare_candidate_site(chain, res, hit_id, ref_site["pdb_id"], smiles_cache)
            if not ok:
                failures.append({"phase": "phase2_candidate", "site": cand_tag, "reason": "candidate ligand protonation/pocket extraction failed"})
                continue
            cand_ifp, err, _ = rp.run_site_scoped(cand_site, fp, pif)
            if cand_ifp is None:
                failures.append({"phase": "phase2_candidate", "site": cand_tag, "reason": f"ProLIF fingerprinting failed: {err}"})
                continue
            hit_ifps_out[cand_site["site_id"]] = cand_ifp

            hit_ca = rp.get_ca_positions(cand_site, transform=transformation)
            pocket_rmsd = rp.calculate_pocket_rmsd(ref_ca, hit_ca)

            mapping = rp.build_residue_correspondence(ref_site, cand_site)
            if mapping is None:
                failures.append({"phase": "phase2_candidate", "site": cand_tag, "reason": "no TM-align transform on file for this (ref, hit) pair"})
                continue
            canon_hit_ifp = rp.canonicalize_ifp_for_alignment(cand_ifp, protein_mapping=mapping)
            hit_bits_all = rp.flatten_canon_bits(canon_hit_ifp)
            hit_bits = _drop_vdw_only_bits(hit_bits_all)
            if not hit_bits:
                failures.append({"phase": "phase2_candidate", "site": cand_tag, "reason": "candidate produced zero mapped non-VdW interaction bits (no aligned-residue overlap, or VdW-only)"})
                continue

            for p_idx, ref_ifp in ref_groups_ifp.items():
                canon_ref_ifp = rp.canonicalize_ifp_for_alignment(ref_ifp)
                ref_bits_all = rp.flatten_canon_bits(canon_ref_ifp)
                ref_bits = _drop_vdw_only_bits(ref_bits_all)
                if not ref_bits:
                    continue
                matched_bits = ref_bits & hit_bits
                score = len(matched_bits) / len(ref_bits)
                if threshold_counts is not None:
                    threshold_counts["n_scores_computed"] = threshold_counts.get("n_scores_computed", 0) + 1
                    if score == 0:
                        threshold_counts["n_zero_overlap"] = threshold_counts.get("n_zero_overlap", 0) + 1
                    elif score <= MIN_SCORE:
                        threshold_counts["n_subthreshold"] = threshold_counts.get("n_subthreshold", 0) + 1
                    else:
                        threshold_counts["n_above_threshold"] = threshold_counts.get("n_above_threshold", 0) + 1
                if score <= MIN_SCORE:
                    continue
                score_with_vdw = len(ref_bits_all & hit_bits_all) / len(ref_bits_all) if ref_bits_all else None
                key = (chain, res.name, str(res.seqid.num))
                cand_p_scores.setdefault(key, {})[p_idx] = {
                    "score": score, "n_matched": len(matched_bits), "score_with_vdw": score_with_vdw,
                    "n_ca_mapped": len(mapping), "pocket_rmsd": pocket_rmsd,
                }
        except Exception as e:
            # A single malformed candidate (e.g. an RDKit KekulizeException)
            # must not crash the whole reference site's task and discard
            # every other candidate already scored for it.
            failures.append({"phase": "phase2_candidate", "site": cand_tag,
                              "reason": f"{type(e).__name__}: {e}"})
            continue

    flat = [(d["n_matched"], key, p_idx, d)
            for key, pdict in cand_p_scores.items() for p_idx, d in pdict.items()]
    flat.sort(key=lambda x: -x[0])
    used_c, used_p, assignments = set(), set(), []
    for n_matched, key, p_idx, d in flat:
        if key not in used_c and p_idx not in used_p:
            used_c.add(key)
            used_p.add(p_idx)
            assignments.append((key, p_idx, d))

    n_phosphates_mimicked = len(used_p)
    results = []
    for (chain, mimic_name, mimic_num), p_idx, d in assignments:
        results.append({
            "ref": ref_site["pdb_id"], "hit": hit_id,
            "ref_chain": ref_site["chain"], "ref_lig": ref_site["lig_resname"],
            "ref_num": ref_site["lig_resnum"], "ref_p_idx": p_idx,
            "mimic": mimic_name, "mimic_chain": chain, "mimic_num": mimic_num,
            "prolif_plif_score": d["score"], "prolif_plif_score_with_vdw": d["score_with_vdw"],
            "n_ca_mapped": d["n_ca_mapped"], "pocket_rmsd": d["pocket_rmsd"],
            "n_ref_phosphates": len(ref_groups_ifp),
            "n_phosphates_mimicked": n_phosphates_mimicked,
        })
    return results


# ── ProcessPoolExecutor worker glue ──

_worker_fp = None
_worker_pif = None


def _init_worker(tmalign_json_path, pockets_dir):
    """CHANGED: now takes pockets_dir too, and re-assigns run_prolif.POCKETS_DIR
    inside every freshly-spawned worker -- same necessity and same mechanism as
    the pre-existing plip_common.set_tmalign_json() call right below it (see
    module docstring point 2). Without this, scoring inside every worker would
    silently read pockets from the ORIGINAL data/pockets/ regardless of what
    the parent process's run_prolif.POCKETS_DIR was patched to, since Windows
    spawn re-imports run_prolif.py fresh in each worker with its unmodified
    default."""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    import prolif as plf
    import phosphate_ifp as pif
    import run_prolif
    from run_prolif import INTERACTIONS
    global _worker_fp, _worker_pif
    _worker_fp = plf.Fingerprint(
        INTERACTIONS, parameters={"VdWContact": {"preset": "rdkit"}}, use_segid=False, count=True,
    )
    _worker_pif = pif
    plip_common.set_tmalign_json(tmalign_json_path)
    run_prolif.POCKETS_DIR = pockets_dir  # NEW


def _ref_site_novdw_bits_task(ref_id, cluster, smiles_cache):
    ref_site = build_ref_site_dict(ref_id, cluster)
    ref_groups, err = prepare_reference_site(ref_site, _worker_fp, _worker_pif, smiles_cache)
    if not ref_groups:
        return ref_site["site_id"], 0, err
    return ref_site["site_id"], ref_busiest_group_novdw_bits(ref_groups), None


def _process_ref_site_task(ref_id, cluster, hits, smiles_cache):
    import run_prolif as rp

    failures = []
    hit_ifps = {}
    eligibility_counts = {}
    threshold_counts = {}
    ref_site = build_ref_site_dict(ref_id, cluster)
    ref_groups, err = prepare_reference_site(ref_site, _worker_fp, _worker_pif, smiles_cache)
    if not ref_groups:
        failures.append({"phase": "phase2_reference", "site": ref_site["site_id"], "reason": err or "no phosphate groups"})
        return [], failures, hit_ifps, eligibility_counts, threshold_counts
    ref_ca = rp.get_ca_positions(ref_site)
    ref_lig_atoms = list(cluster[0][0])
    out = []
    for hit_data in hits:
        hit_id = hit_data["hit"]
        t, u = hit_data["transformation"]["t"], hit_data["transformation"]["u"]
        out.extend(score_hit_against_ref_site(
            ref_site, ref_groups, hit_id, (t, u), ref_lig_atoms, ref_ca, _worker_fp, _worker_pif,
            smiles_cache, failures, hit_ifps, eligibility_counts, threshold_counts
        ))
    return out, failures, hit_ifps, eligibility_counts, threshold_counts


# ── top-level driver (unchanged except initargs at both ProcessPoolExecutor
# call sites, to thread POCKETS_V2_DIR through to _init_worker) ──

def _protonate_ids(ids, label):
    print(f"{label}: protonating {len(ids)} unique structures "
          f"({FINGERPRINT_WORKERS} parallel pdb2pqr30 workers)...")
    t0 = time.time()
    n_ok = 0
    failures = []
    with ThreadPoolExecutor(max_workers=FINGERPRINT_WORKERS) as pool:
        futures = {
            pool.submit(protonate_protein.protonate, pdb_id, MAIN_STRUCT_DIRS, PROTEIN_PROTONATED_DIR): pdb_id
            for pdb_id in ids
        }
        for i, future in enumerate(as_completed(futures), 1):
            pdb_id = futures[future]
            try:
                ok, msg = future.result()
            except Exception as e:
                ok, msg = False, f"{type(e).__name__}: {e}"
            n_ok += ok
            if not ok:
                print(f"  [warn] {pdb_id}: {msg}")
                failures.append({"phase": "phase1_protonation", "site": pdb_id, "reason": msg})
            if (i % 50 == 0) or (i == len(ids)):
                eta = (time.time() - t0) / i * (len(ids) - i)
                print(f"  [{i}/{len(ids)}] {n_ok} ok so far (ETA {fmt_eta(eta)})")
    print(f"{label} done: {n_ok}/{len(ids)} protonated.")
    return n_ok, failures


def run_discovery(run_id, tmalign_json_path, min_tm_score=0.7, min_ref_bits=0, workers=FINGERPRINT_WORKERS):
    plip_common.set_tmalign_json(tmalign_json_path)
    with open(tmalign_json_path) as f:
        tm_data = json.load(f)

    smiles_cache = {}
    if os.path.exists(SMILES_CACHE_PATH):
        with open(SMILES_CACHE_PATH) as f:
            smiles_cache = json.load(f)

    out_dir = os.path.join(PROJECT_ROOT, "results", "motif_analysis")
    os.makedirs(out_dir, exist_ok=True)
    failures_log_path = os.path.join(out_dir, f"discovery_failures_{run_id}.log")
    all_failures = []
    stage_counts = {}

    candidate_refs = [ref_id for ref_id, hits in tm_data.items()
                       if any(h.get("tm_score_1", 0) >= min_tm_score for h in hits)]
    print(f"Building task list: parsing + clustering sites for {len(candidate_refs)} reference structures...")
    t0 = time.time()
    raw_tasks = []
    for i, ref_id in enumerate(candidate_refs, 1):
        valid_hits = [h for h in tm_data[ref_id] if h.get("tm_score_1", 0) >= min_tm_score]
        ref_path = bme.find_structure_file(ref_id, PROJECT_ROOT)
        if not ref_path:
            continue
        st_ref = gemmi.read_structure(ref_path)
        for cluster in bme.get_unique_ref_sites(st_ref):
            raw_tasks.append((ref_id, cluster, valid_hits))
        if i % 500 == 0 or i == len(candidate_refs):
            eta = (time.time() - t0) / i * (len(candidate_refs) - i)
            print(f"  [{i}/{len(candidate_refs)}] {len(raw_tasks)} sites found so far (ETA {fmt_eta(eta)})")
    print(f"Task list built: {len(raw_tasks)} reference sites.")
    stage_counts["task_list_build"] = {
        "reference_structures_with_tm_hits": len(candidate_refs),
        "reference_sites_found": len(raw_tasks),
    }

    if min_ref_bits > 0:
        ref_ids_only = {ref_id.upper() for ref_id, _, _ in raw_tasks}
        ref_ok, ref_failures = _protonate_ids(ref_ids_only, "Phase 0a (reference proteins)")
        all_failures.extend(ref_failures)
        stage_counts["phase0a_reference_protonation"] = {
            "in": len(ref_ids_only), "ok": ref_ok, "failed": len(ref_failures),
        }

        print(f"\nPhase 0b: screening {len(raw_tasks)} reference sites for > {min_ref_bits} "
              f"non-VdW interaction bits ({workers} workers)...")
        print(f"  per-site timeout: {TASK_TIMEOUT}s")
        t0 = time.time()
        bits_by_site_id = {}
        remaining_0b = [(ref_id, cluster) for ref_id, cluster, _ in raw_tasks]
        i = 0
        while remaining_0b:
            pool0b = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                          initargs=(tmalign_json_path, POCKETS_V2_DIR))
            task_iter_0b = iter(remaining_0b)
            pending_0b, submit_time_0b = {}, {}

            def submit_one_0b():
                try:
                    rid, cl = next(task_iter_0b)
                except StopIteration:
                    return None
                f = pool0b.submit(_ref_site_novdw_bits_task, rid, cl, smiles_cache)
                pending_0b[f] = (rid, cl)
                submit_time_0b[f] = time.time()
                return f

            for _ in range(workers):
                if submit_one_0b() is None:
                    break

            pool0b_broken = False
            timed_out_0b = set()
            try:
                while pending_0b:
                    done, _ = wait(list(pending_0b.keys()), timeout=POLL_INTERVAL, return_when=FIRST_COMPLETED)
                    for fut in done:
                        ref_id, cluster = pending_0b.pop(fut)
                        submit_time_0b.pop(fut, None)
                        try:
                            site_id, bits, err = fut.result()
                        except Exception as e:
                            site_id = build_ref_site_dict(ref_id, cluster)["site_id"]
                            bits, err = 0, f"{type(e).__name__}: {e}"
                        bits_by_site_id[site_id] = bits
                        if err:
                            all_failures.append({"phase": "phase0b_ref_screen", "site": site_id, "reason": err})
                        i += 1
                        if i % 50 == 0 or i == len(raw_tasks):
                            eta = (time.time() - t0) / i * (len(raw_tasks) - i)
                            print(f"  [{i}/{len(raw_tasks)}] (ETA {fmt_eta(eta)})")
                        submit_one_0b()

                    now = time.time()
                    timed_out_0b = {f for f in pending_0b if now - submit_time_0b[f] > TASK_TIMEOUT}
                    if timed_out_0b:
                        for fut in timed_out_0b:
                            ref_id, cluster = pending_0b[fut]
                            site_id = build_ref_site_dict(ref_id, cluster)["site_id"]
                            print(f"  [TIMEOUT] {site_id} exceeded {TASK_TIMEOUT}s in Phase 0b -- "
                                  f"sacrificing this site, recreating pool")
                            bits_by_site_id[site_id] = 0
                            all_failures.append({"phase": "phase0b_ref_screen", "site": site_id,
                                                  "reason": f"TimeoutError: exceeded {TASK_TIMEOUT}s per-site timeout"})
                            i += 1
                        pool0b_broken = True
                        break
            except BrokenProcessPool:
                print("  [pool broken] a worker died unexpectedly in Phase 0b -- recreating pool")
                pool0b_broken = True
            finally:
                # Terminate the real worker processes BEFORE calling
                # shutdown(), not after: shutdown() clears pool._processes'
                # bookkeeping, so snapshotting it afterward finds nothing to
                # kill, leaving the OS processes alive and leaked.
                if pool0b_broken:
                    try:
                        for p in list(pool0b._processes.values()):
                            if p.is_alive():
                                p.terminate()
                    except Exception as e:
                        print(f"  [warn] worker cleanup in Phase 0b hit {type(e).__name__}: {e}")
                pool0b.shutdown(wait=False, cancel_futures=True)

            leftover_0b = [pending_0b[f] for f in pending_0b if f not in timed_out_0b]
            remaining_0b = leftover_0b + list(task_iter_0b)

        tasks = [t for t in raw_tasks
                 if bits_by_site_id.get(build_ref_site_dict(t[0], t[1])["site_id"], 0) > min_ref_bits]
        n_screen_errors = sum(1 for f in all_failures if f["phase"] == "phase0b_ref_screen")
        print(f"  kept {len(tasks)}/{len(raw_tasks)} reference sites "
              f"({len(raw_tasks) - len(tasks)} dropped for <= {min_ref_bits} non-VdW bits)")
        stage_counts["phase0b_reference_screening"] = {
            "in": len(raw_tasks), "kept": len(tasks),
            "dropped_low_signal": len(raw_tasks) - len(tasks) - n_screen_errors,
            "errored": n_screen_errors,
        }
        if all_failures:
            write_failure_log(failures_log_path, run_id, all_failures, step_label="Step 7 discovery")
    else:
        tasks = raw_tasks

    ref_hit_ids = set()
    for ref_id, cluster, hits in tasks:
        ref_hit_ids.add(ref_id.upper())
        ref_hit_ids.update(h["hit"].upper() for h in hits)

    phase1_ok, hit_failures = _protonate_ids(ref_hit_ids, "Phase 1")
    all_failures.extend(hit_failures)
    stage_counts["phase1_protonation"] = {
        "in": len(ref_hit_ids), "ok": phase1_ok, "failed": len(hit_failures),
    }
    if all_failures:
        write_failure_log(failures_log_path, run_id, all_failures, step_label="Step 7 discovery")
        print(f"  ({len(all_failures)} failures logged so far to {os.path.basename(failures_log_path)})")

    n_pairings = sum(len(t[2]) for t in tasks)
    print(f"\nPhase 2: {len(tasks)} reference sites, {n_pairings} (ref_site, hit) pairings to score...")
    print(f"  per-site timeout: {TASK_TIMEOUT}s | checkpoint every {CHECKPOINT_EVERY} sites")
    n_failures_before_phase2 = len(all_failures)
    eligibility_totals = defaultdict(int)
    threshold_totals = defaultdict(int)

    checkpoint_path = os.path.join(out_dir, f"prolif_discovery_results_{run_id}.CHECKPOINT.json")

    def write_checkpoint(assignments, done_count):
        tmp = checkpoint_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(assignments, f)
        os.replace(tmp, checkpoint_path)
        print(f"  [checkpoint] {len(assignments)} assignments, {done_count}/{len(tasks)} sites -> "
              f"{os.path.basename(checkpoint_path)}")

    all_assignments = []
    all_hit_ifps = {}
    done_count = 0
    t0 = time.time()
    remaining = list(tasks)
    round_num = 0

    while remaining:
        round_num += 1
        if round_num > 1:
            print(f"  (worker pool round {round_num}, {len(remaining)} sites still queued)")
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                    initargs=(tmalign_json_path, POCKETS_V2_DIR))
        task_iter = iter(remaining)
        pending, submit_time, task_timeout = {}, {}, {}

        def submit_one():
            # Throttled submission: only ever ~`workers` futures in flight at
            # once, so a future's submit_time is a valid proxy for when it
            # actually started (a worker is free the instant we submit).
            # Submitting everything upfront would queue most tasks behind
            # busy workers, and that queue-wait time would silently count
            # against their timeout budget.
            try:
                t = next(task_iter)
            except StopIteration:
                return None
            fut = pool.submit(_process_ref_site_task, t[0], t[1], t[2], smiles_cache)
            pending[fut] = t
            submit_time[fut] = time.time()
            # Timeout scales with how many hits this reference needs to
            # score -- a flat per-site timeout would punish a reference with
            # a large valid hit count (e.g. an XChem/fragment-screening-style
            # target with hundreds of hits) as hard as a single pathological
            # hit, even though scoring time scales with hit count for an
            # otherwise well-behaved reference.
            task_timeout[fut] = min(MAX_TASK_TIMEOUT, max(TASK_TIMEOUT, len(t[2]) * SECONDS_PER_HIT))
            return fut

        for _ in range(workers):
            if submit_one() is None:
                break

        pool_broken = False
        timed_out_futs = set()
        try:
            while pending:
                done, _ = wait(list(pending.keys()), timeout=POLL_INTERVAL, return_when=FIRST_COMPLETED)
                for fut in done:
                    ref_id, cluster, hits = pending.pop(fut)
                    submit_time.pop(fut, None)
                    try:
                        assignments, failures, hit_ifps, elig_counts, thresh_counts = fut.result()
                        all_assignments.extend(assignments)
                        all_failures.extend(failures)
                        all_hit_ifps.update(hit_ifps)
                        for k, v in elig_counts.items():
                            eligibility_totals[k] += v
                        for k, v in thresh_counts.items():
                            threshold_totals[k] += v
                    except Exception as e:
                        all_failures.append({"phase": "phase2_reference", "site": ref_id,
                                              "reason": f"{type(e).__name__}: {e}"})
                        print(f"  [error] {ref_id}: {type(e).__name__}: {e}")
                    done_count += 1
                    if done_count % 20 == 0 or done_count == len(tasks):
                        eta = (time.time() - t0) / done_count * (len(tasks) - done_count)
                        print(f"  [{done_count}/{len(tasks)}] {len(all_assignments)} assignments, "
                              f"{len(all_failures)} failures so far (ETA {fmt_eta(eta)})")
                        if all_failures:
                            write_failure_log(failures_log_path, run_id, all_failures, step_label="Step 7 discovery")
                    if done_count % CHECKPOINT_EVERY == 0:
                        write_checkpoint(all_assignments, done_count)
                    submit_one()  # keep exactly `workers` futures in flight

                now = time.time()
                timed_out_futs = {f for f in pending if now - submit_time[f] > task_timeout[f]}
                if timed_out_futs:
                    for fut in timed_out_futs:
                        ref_id, _, hits = pending[fut]
                        limit = task_timeout[fut]
                        print(f"  [TIMEOUT] {ref_id} ({len(hits)} hits) exceeded {limit:.0f}s -- "
                              f"sacrificing this site, recreating pool")
                        all_failures.append({"phase": "phase2_reference", "site": ref_id,
                                              "reason": f"TimeoutError: exceeded {limit:.0f}s per-site timeout "
                                                        f"({len(hits)} hits)"})
                        done_count += 1
                    pool_broken = True
                    break
        except BrokenProcessPool:
            print("  [pool broken] a worker died unexpectedly -- recreating pool for the remaining sites")
            pool_broken = True
        finally:
            # See the matching comment in the Phase 0b block above --
            # terminate real processes BEFORE shutdown(), not after.
            if pool_broken:
                try:
                    for p in list(pool._processes.values()):
                        if p.is_alive():
                            p.terminate()
                except Exception as e:
                    print(f"  [warn] worker cleanup hit {type(e).__name__}: {e}")
            pool.shutdown(wait=False, cancel_futures=True)

        # Requeue anything still in flight (minus whatever we just sacrificed
        # to a timeout) plus anything never even submitted this round.
        leftover_in_flight = [pending[f] for f in pending if f not in timed_out_futs]
        remaining = leftover_in_flight + list(task_iter)

    out_path = os.path.join(out_dir, f"prolif_discovery_results_{run_id}.json")
    with open(out_path, "w") as f:
        json.dump(all_assignments, f, indent=2)
    print(f"\nDone. {len(all_assignments)} assignments -> {out_path}")
    if all_failures:
        write_failure_log(failures_log_path, run_id, all_failures, step_label="Step 7 discovery")
        print(f"{len(all_failures)} total failures logged -> {failures_log_path}")
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    n_phase2_failures = len(all_failures) - n_failures_before_phase2
    stage_counts["phase2_eligibility_filter"] = dict(eligibility_totals)
    stage_counts["phase2_scoring"] = {
        "reference_sites": len(tasks),
        "pairings_attempted": n_pairings,
        "assignments_produced": len(all_assignments),
        "failed": n_phase2_failures,
        **dict(threshold_totals),
    }
    stage_counts_path = os.path.join(out_dir, f"discovery_run_summary_{run_id}.json")
    with open(stage_counts_path, "w", encoding="utf-8") as f:
        json.dump({
            "run_id": run_id, "min_tm_score": min_tm_score, "min_ref_bits": min_ref_bits,
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stages": stage_counts,
            "total_failures": len(all_failures),
        }, f, indent=2)
    print(f"Wrote per-stage run summary -> {stage_counts_path}")

    import prolif as plf
    from run_prolif import INTERACTIONS
    fresh_fp = plf.Fingerprint(
        INTERACTIONS, parameters={"VdWContact": {"preset": "rdkit"}}, use_segid=False, count=True,
    )
    fresh_fp.site_ids = list(all_hit_ifps.keys())
    fresh_fp.ifp = dict(enumerate(all_hit_ifps.values()))
    fp_pickle_path = os.path.join(out_dir, f"prolif_fingerprint_from_discovery_{run_id}.pkl")
    fresh_fp.to_pickle(fp_pickle_path)
    print(f"Wrote fresh hit-fingerprint pickle ({len(all_hit_ifps)} sites) -> {fp_pickle_path}")

    return out_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--tmalign", default=None)
    parser.add_argument("--min-tm-score", type=float, default=0.7)
    parser.add_argument("--min-ref-bits", type=int, default=0)
    args = parser.parse_args()

    tm_path = args.tmalign
    if tm_path is None:
        results_dir = os.path.join(PROJECT_ROOT, "results")
        clean = os.path.join(results_dir, f"tmalign_results_{args.run_id}_clean.json")
        plain = os.path.join(results_dir, f"tmalign_results_{args.run_id}.json")
        tm_path = clean if os.path.exists(clean) else plain
        if not os.path.exists(tm_path):
            raise FileNotFoundError(f"No TM-align results for run_id={args.run_id} (checked {clean}, {plain})")

    run_discovery(args.run_id, tm_path, min_tm_score=args.min_tm_score, min_ref_bits=args.min_ref_bits)
