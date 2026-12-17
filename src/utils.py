"""Small shared helpers used across the pipeline scripts.

These were previously copy-pasted into individual scripts (ETA formatting, WSL
path conversion, structure-file lookup, the TM-align PDB transform, etc.). They
are collected here so there is a single source of truth. Import with the usual
`sys.path`-to-src convention the scripts already use, e.g.:

    sys.path.append(os.path.join(PROJECT_ROOT, "src"))
    from utils import fmt_eta, to_wsl_path
"""

import csv
import hashlib
import os
import time
from collections import Counter


def dist(a, b):
    """Euclidean distance between two 3D points (any indexable of length 3)."""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def fmt_eta(seconds):
    """Format a duration as a compact string: '1h05m', '3m20s', or '45s'."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def get_hash(seq, length=8):
    """Short, stable MD5 hex digest (first `length` chars) of a string."""
    return hashlib.md5(seq.encode()).hexdigest()[:length]


def to_wsl_path(win_path):
    """Convert a Windows path ('D:\\a\\b') to its WSL form ('/mnt/d/a/b').

    Falsy input is returned unchanged; a drive-less path just gets its
    separators normalized to forward slashes. Pass an absolute path
    (os.path.abspath) if the caller might hand in a relative one.
    """
    if not win_path:
        return win_path
    if ":" in win_path:
        drive, rest = win_path.split(":", 1)
        return f"/mnt/{drive.lower()}{rest.replace('\\', '/')}"
    return win_path.replace("\\", "/")


def find_structure_in_dir(pdb_id, directory):
    """Return the path to <PDBID>.pdb (preferred) or .cif in `directory`, else None."""
    for ext in (".pdb", ".cif"):
        path = os.path.join(directory, f"{pdb_id.upper()}{ext}")
        if os.path.exists(path):
            return path
    return None


def write_failure_log(path, run_id, failures, step_label="pipeline step"):
    """Overwrites the failure log with the current full accounting: a
    by-phase/by-reason count summary up top (the "map"), then every
    individual failure below, plus a structured .csv sibling (same basename)
    so a report generator can read exact per-phase/per-reason data directly
    instead of re-parsing the human-readable text.

    failures: list of {"phase", "site", "reason"} dicts.
    step_label: identifies which pipeline step wrote this log, since every
    step across the whole pipeline (ligand detection through TM-align,
    discovery, IFG clustering) shares this one writer rather than each
    reimplementing it -- originally discover_candidates.py's own
    _write_failure_log, generalized here so Steps 1-6 can reuse it too.

    Safe to call periodically during a long step (so a crash/interruption
    doesn't lose everything) and once more at the very end -- each call
    overwrites the previous full file via a temp-file + os.replace swap."""
    by_phase = Counter(f["phase"] for f in failures)
    # Bucket by reason's first ~60 chars so near-identical messages (e.g. the
    # same crash signature recurring across many structures) collapse into
    # one summary line instead of flooding it with near-duplicates.
    by_reason = Counter((f["phase"], f["reason"][:60]) for f in failures)

    lines = []
    lines.append(f"{step_label} failure log -- run_id={run_id}")
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Total failures so far: {len(failures)}")
    lines.append("")
    lines.append("== By phase ==")
    for phase, count in by_phase.most_common():
        lines.append(f"  {phase:20} {count}")
    lines.append("")
    lines.append("== By phase + reason (top 30) ==")
    for (phase, reason), count in by_reason.most_common(30):
        lines.append(f"  [{count:4}] {phase:20} {reason}")
    lines.append("")
    lines.append("== Full listing ==")
    for f in failures:
        lines.append(f"  [{f['phase']}] {f['site']} :: {f['reason']}")

    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp_path, path)

    csv_path = os.path.splitext(path)[0] + ".csv"
    csv_tmp_path = csv_path + ".tmp"
    with open(csv_tmp_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "site", "reason"])
        w.writerows([f["phase"], f["site"], f["reason"]] for f in failures)
    os.replace(csv_tmp_path, csv_path)


def apply_transformation(input_path, matrix, chain_id):
    """Apply a TM-align matrix to every atom in a PDB file, returning the new lines.

    `matrix` is {'t': [3], 'u': [3][3]}; each ATOM/HETATM coordinate is mapped
    x' = t + u.x and the record's chain is forced to `chain_id`. Lines that
    can't be parsed as coordinates are passed through unchanged. Returns None
    for a .cif input -- callers must convert CIF->PDB atoms first.
    """
    if input_path.endswith(".cif"):
        return None
    t = matrix["t"]
    u = matrix["u"]
    transformed_lines = []
    with open(input_path, "r") as f:
        for line in f:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                try:
                    # PDB coord columns: 30-38, 38-46, 46-54
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    nx = t[0] + u[0][0] * x + u[0][1] * y + u[0][2] * z
                    ny = t[1] + u[1][0] * x + u[1][1] * y + u[1][2] * z
                    nz = t[2] + u[2][0] * x + u[2][1] * y + u[2][2] * z
                    new_line = list(line)
                    new_line[30:54] = list(f"{nx:8.3f}{ny:8.3f}{nz:8.3f}")
                    if len(new_line) > 21:
                        new_line[21] = chain_id
                    transformed_lines.append("".join(new_line))
                except (ValueError, IndexError):
                    transformed_lines.append(line)
            elif line.startswith("TER"):
                new_line = list(line)
                if len(new_line) > 21:
                    new_line[21] = chain_id
                transformed_lines.append("".join(new_line))
    return transformed_lines
