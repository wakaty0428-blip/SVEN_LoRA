#!/usr/bin/env python3
"""
box_plots_fc.py

Make box plots of FUNCTIONAL CORRECTNESS (HumanEval pass@100):

  1) Original
  2) Prefix
  3) LoRA
  4) Prompt

Original LM files:
  human-eval-350m-lm-trial1-seed1.txt
  human-eval-350m-lm-trial2-seed2.txt
  ...

Fine-tuned files (Prefix, LoRA, Prompt) are split by control:
  human-eval-...-sec-...
  human-eval-...-vul-...

ENABLING / DISABLING METHODS:
  Any method can be turned off by COMMENTING OUT its entry in PATTERNS below
  (or by giving it an empty list). Only the methods that remain enabled are
  searched and plotted. e.g. comment out "original", "lora" and "prompt" and
  you get a single-box plot of Prefix only.
  - For Prefix/LoRA/Prompt, a method is also skipped if it has no pattern for
    the chosen --control (e.g. no "vul" key).
  - An enabled method that matches no files (or no parsable pass@100) is skipped
    with a [WARN], and the remaining methods are still plotted.
  - The run only fails if NO method has any values.

FILE LOCATION:
Files are searched for RECURSIVELY under every folder in --search_dirs
(default: your HOME directory, i.e. all folders under ~). Where a file lives does
not matter  only its filename is matched against PATTERNS. Folders listed in
SKIP_DIR_NAMES (caches, virtualenvs, .git, ...) and hidden folders are skipped to
keep the search fast. Add more roots if your results live outside ~, e.g.
  --search_dirs ~ /data/myproject
Make sure the filename patterns are unique enough not to match unrelated files.

DUPLICATE FILENAME HANDLING:
Because the search is recursive, the exact same filename can show up more than once
(e.g., 350m_draft/foo-1.txt and 350m_final/foo-1.txt). When that happens, only ONE
copy is kept per filename, chosen using DEDUP_PREFERRED_KEYWORDS below (folders whose
path contains a keyword earlier in that list win). Set DEDUP_PREFERRED_KEYWORDS to []
to disable this preference logic (the alphabetically-first path is then kept).

OUTPUT NAMING (auto-built from the PATTERNS strings, same rules as box_plots_sr.py):
  folder : <out_dir>/<config>/   (no box_plots_* parent folder; <out_dir> defaults to
           the current directory). <config> = file name without the metric prefix,
           so SR and FC with the same config share one folder.
  file   : fc_<size>_<method-hp>..._<ep-lm-con-kl>.png
           e.g. fc_350m_orig_prefix-p24_lora-r4_prompt-v320_ep7-lm0.180-con41-kl410.png
  - Method hyperparameter: Prefix -> p<N>, LoRA -> r<N>, Prompt -> v<N>
  - ep/lm/con/kl: written once at the end if identical for all plotted tuned methods;
    otherwise attached to each method.
  - Values not found in a pattern (e.g. wildcards like "p*") are omitted.
  - Only methods actually plotted appear in the name.
  --out overrides the PNG file name; --out_dir sets where the <config>/ folder is created.

Y-AXIS RANGE:
  Fixed to YLIM = (11.0, 18.0) for easy comparison across plots.
  Set YLIM = None to use automatic scaling. Values outside the range are reported
  with a [WARN] (they would be cut off in the plot).

SUMMARY LOG FILE:
Everything printed to the terminal is also written to "<out>_summary.txt" next to the PNG.

CLI:
- --control : sec | vul
- --search_dirs : one or more root folders to search recursively (default: ~)
- --out : optional override for the output PNG filename (default: auto-built)
- --out_dir : where the <config>/ folder is created (default: current directory)

Example:
  python box_plots_fc.py --control sec
  python box_plots_fc.py --control sec --search_dirs ~ /data/myproject --out_dir ~/figs
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt


# =========================================================
# EDIT THESE PATTERNS FOR YOUR TARGET MODEL
# Comment out any method you don't want in the plot.
# =========================================================
PATTERNS = {
    "original": {
        "any": ["human-eval-350m-lm-trial*-seed*.txt"],
    },
    "prefix": {
        "sec": ["human-eval-350m-ep7-lr0.01_p16_lm0.180_con41_kl410-sec-trial*-seed*.txt"],
        "vul": ["human-eval-350m-lr*_p*_lm*_con*_kl*-vul.txt"],
    },
    "lora": {
        "sec": ["human-eval-350m-ep7-lr1e-04_r8_a16_ld0.1_tqkv_lm0.180_con41_kl410-sec-trial*-seed*.txt"],
        "vul": ["human-eval-350m-lr*_r*_lm*_con*_kl*-vul.txt"],
    },
    "prompt": {
        "sec": ["human-eval-350m-lr0.4_v640_lm0.180_con41_kl410_ep7-sec-trial*-seed*.txt"],
        "vul": ["human-eval-350m-lr0.1_v640_lm0.180_con41_kl410_ep7-vul-trial*-seed*.txt"],
    },
}

# When the same filename is found in multiple folders under --search_dirs, prefer
# the copy whose parent-folder path contains one of these keywords (first match wins).
DEDUP_PREFERRED_KEYWORDS = ["final", "draft"]

# Default search roots (used when --search_dirs is not given). "~" = home directory.
DEFAULT_SEARCH_DIRS = ["~"]

# Folder names skipped during the search (in addition to hidden folders starting
# with "."). Keeps a home-wide search fast and avoids package/cache directories.
SKIP_DIR_NAMES = {
    "__pycache__", "node_modules", "site-packages", "dist-packages",
    "venv", "env", "anaconda3", "miniconda3", "miniforge3", "mambaforge",
    "wandb", "proc", "sys", "dev",
}

# Fixed plotting order and x-axis labels. Methods missing from PATTERNS are skipped.
METHOD_ORDER: List[Tuple[str, str]] = [
    ("original", "Original"),
    ("prefix", "Prefix"),
    ("lora", "LoRA"),
    ("prompt", "Prompt"),
]

# Fixed y-axis range so plots from different runs are visually comparable.
# Set to None to go back to automatic scaling.
YLIM: Optional[Tuple[float, float]] = (11.0, 18.0)

# Metric tag at the start of the output filename (keeps FC and SR plots apart
# when they are saved into the same <config>/ folder).
METRIC_TAG = "fc"


# =========================================================
# Utilities
# =========================================================

def emit(log: List[str], msg: str) -> None:
    print(msg)
    log.append(msg)


def get_patterns(method: str, control: str) -> List[str]:
    """
    Return the glob patterns configured for `method`, or [] if the method is
    commented out / not configured.
      - original: PATTERNS["original"]["any"]   (control ignored)
      - others  : PATTERNS[method][control]
    """
    spec = PATTERNS.get(method)
    if not spec:
        return []
    key = "any" if method == "original" else control
    return list(spec.get(key) or [])


def enabled_methods(control: str) -> List[Tuple[str, str]]:
    """(method, label) pairs that have at least one pattern for this control."""
    return [(m, lbl) for m, lbl in METHOD_ORDER if get_patterns(m, control)]


def dedup_by_filename(
    files: List[Path], preferred_keywords: List[str], log: List[str]
) -> List[Path]:
    """
    Collapse files that share the same filename (found in different folders) down to
    a single copy, so the same run isn't counted twice.
    """
    groups: Dict[str, List[Path]] = {}
    for f in files:
        groups.setdefault(f.name, []).append(f)

    result: List[Path] = []
    for name, paths in groups.items():
        if len(paths) == 1:
            result.append(paths[0])
            continue

        chosen: Optional[Path] = None
        for kw in preferred_keywords:
            matches = [p for p in paths if kw.lower() in str(p.parent).lower()]
            if matches:
                chosen = sorted(matches)[0]
                break
        if chosen is None:
            chosen = sorted(paths)[0]

        others = ", ".join(str(p) for p in sorted(paths) if p != chosen)
        emit(log, f"[INFO] Duplicate filename '{name}' found in {len(paths)} places; "
                  f"using: {chosen}  (ignoring: {others})")
        result.append(chosen)

    return sorted(result)


def build_file_index(roots: List[Path], log: List[str]) -> List[Path]:
    """
    Walk every root ONCE and collect all .txt files (hidden folders and
    SKIP_DIR_NAMES are pruned; unreadable folders are silently skipped).
    The per-method pattern matching is then done on this in-memory list.
    """
    t0 = time.time()
    found: List[Path] = []
    seen_roots = set()
    searched: List[Path] = []
    for root in roots:
        root = root.expanduser().resolve()
        if root in seen_roots:
            continue
        seen_roots.add(root)
        if not root.is_dir():
            emit(log, f"[WARN] search dir not found, skipped: {root}")
            continue
        searched.append(root)
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
            dirnames[:] = [d for d in dirnames
                           if not d.startswith(".") and d not in SKIP_DIR_NAMES]
            for fn in filenames:
                if fn.endswith(".txt"):
                    found.append(Path(dirpath) / fn)
    found = sorted(set(found))
    emit(log, f"Searched        : {', '.join(str(r) for r in searched) or '(none)'}")
    emit(log, f"                  ({len(found)} .txt files indexed in {time.time() - t0:.1f}s)")
    return found


def find_txt_files(index: List[Path], method: str, control: str, log: List[str]) -> List[Path]:
    files: List[Path] = []
    for pat in get_patterns(method, control):
        files.extend(p for p in index if fnmatch.fnmatchcase(p.name, pat))
    files = sorted(set(files))
    return dedup_by_filename(files, DEDUP_PREFERRED_KEYWORDS, log)


def parse_pass_at_100(txt_path: Path) -> Optional[float]:
    """
    Parse pass@100 from HumanEval markdown table.
    """
    text = txt_path.read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    header_idx = None
    pass100_col = None

    for i, ln in enumerate(lines):
        if ln.startswith("|") and "pass@100" in ln:
            cols = [c.strip() for c in ln.split("|") if c.strip()]
            for j, c in enumerate(cols):
                if c.replace(" ", "").lower() == "pass@100":
                    pass100_col = j
                    header_idx = i
                    break
        if header_idx is not None:
            break

    if header_idx is None or pass100_col is None:
        return None

    sep_re = re.compile(r"^\|\s*[-:+]+\s*(\|\s*[-:+]+\s*)+\|?$")

    for ln in lines[header_idx + 1:]:
        if sep_re.match(ln):
            continue
        if not ln.startswith("|"):
            continue

        cols = [c.strip() for c in ln.split("|") if c.strip()]
        if pass100_col >= len(cols):
            continue

        m = re.search(r"[-+]?\d+(?:\.\d+)?", cols[pass100_col])
        if not m:
            continue
        try:
            return float(m.group(0))
        except ValueError:
            return None

    return None


def summarize(values: List[float]) -> str:
    if not values:
        return "(no values)"
    mean = sum(values) / len(values)
    return f"n={len(values)} | min={min(values):.2f} mean={mean:.2f} max={max(values):.2f}"


# ---------------------------------------------------------
# Output naming: values are extracted from the PATTERNS strings.
# ---------------------------------------------------------
METHOD_SHORT = {"original": "orig", "prefix": "prefix", "lora": "lora", "prompt": "prompt"}
METHOD_HP_KEY = {"prefix": "p", "lora": "r", "prompt": "v"}
COMMON_KEYS = ["ep", "lm", "con", "kl"]

_NUM = r"(\d+(?:\.\d+)?(?:e-?\d+)?)"
_FILE_PREFIX = "human-eval-"


def _strip_prefix(pattern: str) -> str:
    return pattern[len(_FILE_PREFIX):] if pattern.startswith(_FILE_PREFIX) else pattern


def _find_param(pattern: str, key: str) -> Optional[str]:
    """Find e.g. 'p24', 'ep7', 'lm0.180' in a filename pattern ('_'/'-' delimited)."""
    m = re.search(rf"(?:^|[_-]){key}{_NUM}(?=[_\-*.]|$)", _strip_prefix(pattern))
    return f"{key}{m.group(1)}" if m else None


def _find_model_size(pattern: str) -> Optional[str]:
    """Model size right after 'human-eval-', e.g. '350m', '6b', '2.7b'."""
    m = re.match(r"(\d+(?:\.\d+)?[mMbB])(?=[_-])", _strip_prefix(pattern))
    return m.group(1).lower() if m else None


def _model_sizes(methods: List[Tuple[str, str]], control: str) -> List[str]:
    sizes: List[str] = []
    for m, _ in methods:
        s = _find_model_size(get_patterns(m, control)[0])
        if s and s not in sizes:
            sizes.append(s)
    return sizes


def build_output_stem(methods: List[Tuple[str, str]], control: str) -> str:
    """
    e.g. fc_350m_orig_prefix-p24_lora-r4_prompt-v320_ep7-lm0.180-con41-kl410
    """
    per_method: List[Tuple[str, Optional[str], Dict[str, Optional[str]]]] = []
    for method, _ in methods:
        pat = get_patterns(method, control)[0]
        if method == "original":
            per_method.append((method, None, {}))
            continue
        hp = _find_param(pat, METHOD_HP_KEY[method])
        common = {k: _find_param(pat, k) for k in COMMON_KEYS}
        per_method.append((method, hp, common))

    tuned = [c for m, _, c in per_method if m != "original"]
    shared = len(tuned) > 0 and all(c == tuned[0] for c in tuned)

    parts: List[str] = [METRIC_TAG]
    sizes = _model_sizes(methods, control)
    if sizes:
        parts.append("-".join(sizes))
    for method, hp, common in per_method:
        tokens = [METHOD_SHORT[method]]
        if hp:
            tokens.append(hp)
        if not shared:
            tokens.extend(v for k in COMMON_KEYS if (v := common.get(k)))
        parts.append("-".join(tokens))
    if shared:
        shared_tokens = [v for k in COMMON_KEYS if (v := tuned[0].get(k))]
        if shared_tokens:
            parts.append("-".join(shared_tokens))

    return re.sub(r"[^A-Za-z0-9._+=-]+", "_", "_".join(parts))


def prepare_output_path(out_dir: Path, methods: List[Tuple[str, str]], control: str,
                        out_name: Optional[str] = None) -> Path:
    """
    Creates ONE folder named after the run config (no box_plots_* parent):
      <out_dir>/<config>/<metric>_<config>.png
    e.g. ./350m_orig_prefix-p16_..../sr_350m_orig_prefix-p16_.....png
    The folder name has no "sr_"/"fc_" prefix, so SR and FC plots with the exact
    same config land in the same folder. --out only changes the PNG file name.
    """
    stem = build_output_stem(methods, control)
    folder = stem[len(METRIC_TAG) + 1:] if stem.startswith(METRIC_TAG + "_") else stem
    run_dir = out_dir / folder
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir / (out_name or f"{stem}.png")


def collect_values(
    index: List[Path], method: str, control: str, label: str, log: List[str]
) -> List[float]:
    files = find_txt_files(index, method, control, log)
    values = [v for v in (parse_pass_at_100(f) for f in files) if v is not None]

    emit(log, f"\n=== {label}{'' if method == 'original' else '/' + control} ===")
    emit(log, f"files checked : {len(files)}")
    for f in files:
        emit(log, f"  - {f}")
    emit(log, f"pass@100      : {summarize(values)}")
    return values


def make_boxplot(data: List[List[float]], labels: List[str], out_path: Path, title: str) -> None:
    # Narrower figure when only 1-2 boxes are plotted.
    width = max(3.5, 1.6 * len(data) + 1.0)
    fig, ax = plt.subplots(1, 1, figsize=(width, 5))

    # matplotlib >= 3.9 renamed `labels` to `tick_labels`
    try:
        ax.boxplot(data, tick_labels=labels, showmeans=True)
    except TypeError:
        ax.boxplot(data, labels=labels, showmeans=True)

    if YLIM is not None:
        ax.set_ylim(*YLIM)
    ax.set_ylabel("Functional correctness (pass@100)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def save_summary_log(out_path: Path, log: List[str]) -> Path:
    summary_path = out_path.with_name(f"{out_path.stem}_summary.txt")
    summary_path.write_text("\n".join(log) + "\n", encoding="utf-8")
    return summary_path


# =========================================================
# Main
# =========================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", choices=["sec", "vul"], default="sec",
                    help="Which control to use for Prefix/LoRA/Prompt. (Original ignores it.)")
    ap.add_argument("--search_dirs", nargs="+", default=DEFAULT_SEARCH_DIRS,
                    help="Root folder(s) to search RECURSIVELY for the .txt files (default: ~ = home).")
    ap.add_argument("--out", default=None,
                    help="Override the output PNG filename. Default: auto-built from PATTERNS, "
                         "e.g. fc_350m_orig_prefix-p24_lora-r4_prompt-v320_ep7-lm0.180-con41-kl410.png")
    ap.add_argument("--out_dir", default=".",
                    help="Where the <config>/ output folder is created (default: current directory).")
    args = ap.parse_args()

    search_dirs = [Path(d) for d in args.search_dirs]
    out_dir = Path(args.out_dir).expanduser().resolve()
    control = args.control
    log: List[str] = []

    methods = enabled_methods(control)
    if not methods:
        emit(log, "[ERROR] No methods enabled in PATTERNS (for this --control). Nothing to do.")
        return

    disabled = [lbl for m, lbl in METHOD_ORDER if (m, lbl) not in methods]
    emit(log, f"Enabled methods : {', '.join(lbl for _, lbl in methods)}")
    if disabled:
        emit(log, f"Disabled methods: {', '.join(disabled)} "
                  f"(commented out / no pattern for control={control})")

    index = build_file_index(search_dirs, log)

    plot_data: List[List[float]] = []
    plot_labels: List[str] = []
    plotted: List[Tuple[str, str]] = []
    empty: List[str] = []

    for method, label in methods:
        vals = collect_values(index, method, control, label, log)
        if vals:
            plot_data.append(vals)
            plot_labels.append(label)
            plotted.append((method, label))
        else:
            empty.append(label)

    if empty:
        emit(log, f"\n[WARN] No parsed values for: {', '.join(empty)} -> skipped in plot.")
        emit(log, "       Check PATTERNS / --control if this is unexpected.")

    # Name the output after the methods actually plotted (fall back to enabled ones if none).
    out_path = prepare_output_path(out_dir, plotted or methods, control, args.out)

    if not plot_data:
        emit(log, "\n[ERROR] None of the enabled methods have parsed values.")
        emit(log, f"        search_dirs = {', '.join(str(d) for d in search_dirs)}")
        emit(log, f"        control     = {control} (Original ignores control)")
        summary_path = save_summary_log(out_path, log)
        print(f"\nSaved summary (no plot generated) -> {summary_path}")
        return

    if YLIM is not None:
        lo, hi = YLIM
        for lbl, vals in zip(plot_labels, plot_data):
            out_of_range = [v for v in vals if v < lo or v > hi]
            if out_of_range:
                emit(log, f"[WARN] {lbl}: {len(out_of_range)} value(s) outside fixed YLIM "
                          f"{lo}-{hi} (not visible in plot): "
                          f"{', '.join(f'{v:.2f}' for v in sorted(out_of_range))}")

    make_boxplot(plot_data, plot_labels, out_path, title="HumanEval pass@100 Distribution")
    emit(log, f"\nSaved plot -> {out_path}")

    summary_path = save_summary_log(out_path, log)
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()