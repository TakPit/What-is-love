#!/usr/bin/env python3
"""
Build reproducible ablation-comparison tables from Phase 1/Phase 2 output folders.

The script is designed for this project's HPC output naming conventions, but it is
also tolerant of ad-hoc folders and zipped bundles downloaded from HPC.

It does NOT require Phase 2 semantic-axis-preparation outputs. When files like
item_summary.csv or coverage_by_label.csv are missing, it reconstructs practical
coverage/provenance tables from:
  - config*.run.json
  - config*.axes_by_label.json
  - config*.target_axis_scores.csv

Typical usage from the repository root or from a folder containing exported zips:

  python build_ablation_comparison.py \
    --root . \
    --extract-zips \
    --out-dir results/ablation_comparison

Outputs are written as CSV files and, if openpyxl is installed, also as one Excel
workbook.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


ESSENTIAL_PHASE2_SUFFIXES = [
    "run.json",
    "field_summary.csv",
    "target_axis_scores.csv",
    "pairwise_similarity_timeseries.csv",
]
OPTIONAL_PHASE2_SUFFIXES = [
    "target_trajectory_summary.csv",
    "pairwise_similarity_summary.csv",
    "target_neighbors.csv",
    "axes_by_label.json",
]
IMPORTANT_PAIRS = {
    "desire__love",
    "baby__desire",
    "desire__kiss",
    "heart__love",
    "kiss__love",
    "baby__love",
}


@dataclass
class Phase2Run:
    analysis_id: str
    canonical_run: str
    run_name: str
    phase2_dir: Path
    run_json_path: Path
    run_id: str
    balance_type: str
    genres: str
    seed: Optional[int]
    labels_full: List[str]
    labels_for_comparison: List[str]
    start_label: str
    end_label: str
    config_path: str
    phase1_ready_json: str
    aligned_root: str
    targets: List[str]
    axes: List[str]
    include_in_main_table: bool
    notes: str


def safe_read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_name(text: str) -> str:
    text = text.strip().replace(" ", "_")
    text = re.sub(r"[^A-Za-z0-9_.=-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unnamed"


def extract_run_id(run_data: Dict[str, Any], run_json_path: Path) -> str:
    candidates = [
        str(run_data.get("phase1_ready_json", "")),
        str(run_data.get("aligned_root", "")),
    ]
    for text in candidates:
        m = re.search(r"alignment/sgns/([^/]+)/phase2_ready\.json", text)
        if m:
            return m.group(1)
        m = re.search(r"alignment/sgns/([^/]+)$", text)
        if m:
            return m.group(1)
    # Fallback: search path text for a likely run id.
    ptxt = str(run_json_path)
    m = re.search(r"(\d{4}(?:_\d{4})+[^/\\]*)", ptxt)
    if m:
        return m.group(1)
    return "unknown_run_id"


def infer_genres_from_run_id(run_id: str) -> str:
    m = re.search(r"__genre_balanced_([^_]+)_seed\d+", run_id)
    if not m:
        return "all_or_original_mix"
    token = m.group(1)
    return ",".join(token.split("-"))


def infer_seed(run_id: str) -> Optional[int]:
    m = re.search(r"seed(\d+)", run_id)
    return int(m.group(1)) if m else None


def infer_balance_type(run_id: str) -> str:
    if "__genre_balanced_" in run_id:
        return "genre_and_size_balanced_fixed_quotas"
    if "__equal_tokens" in run_id:
        return "size_balanced_equal_tokens"
    return "unbalanced_whole_corpus"


def infer_canonical_run(run_id: str, labels: Sequence[str], run_name: str) -> Tuple[str, bool, str]:
    seed = infer_seed(run_id)
    label0 = labels[0] if labels else "unknown"
    genres = infer_genres_from_run_id(run_id)

    if infer_balance_type(run_id) == "unbalanced_whole_corpus":
        # Config1 is the main unbalanced baseline. We compare from 1970 onward.
        return "main_unbalanced", True, "raw whole-corpus signal; 1960s dropped in comparison summaries"

    if "__equal_tokens" in run_id:
        canonical = f"size_balanced_seed{seed}" if seed is not None else "size_balanced"
        return canonical, seed == 47, "tests corpus-size/bin-size confound"

    if "__genre_balanced_" in run_id:
        if genres == "pop,rock,rb,country,rap" or "rap" in genres.split(","):
            canonical = f"genre5_80s_rap_seed{seed}" if seed is not None else "genre5_80s_rap"
            return canonical, seed == 47, "tests whether rap exclusion changed the controlled modern-period story"
        if label0.startswith("1970"):
            canonical = f"genre4_70s_seed{seed}" if seed is not None else "genre4_70s"
            return canonical, seed == 47, "controls both size and genre mix from 1970s onward"
        canonical = f"genre_balanced_seed{seed}" if seed is not None else "genre_balanced"
        return canonical, seed == 47, "genre-balanced control"

    canonical = normalize_name(f"{run_name}_{run_id}")
    return canonical, False, "unclassified run"


def comparison_labels(labels_full: Sequence[str], drop_1960s: bool) -> List[str]:
    labels = list(labels_full)
    if drop_1960s:
        labels = [lab for lab in labels if not lab.startswith("1960_")]
    return labels


def companion_file(run_json_path: Path, run_name: str, suffix: str) -> Path:
    # suffix examples: field_summary.csv, axes_by_label.json
    return run_json_path.with_name(f"{run_name}.{suffix}")


def find_phase2_runs(scan_roots: Sequence[Path], drop_1960s: bool) -> Tuple[List[Phase2Run], pd.DataFrame]:
    records: List[Dict[str, Any]] = []
    candidates: List[Tuple[Phase2Run, Dict[str, Any], str]] = []

    for root in scan_roots:
        for run_json_path in sorted(root.rglob("config*.run.json")):
            # Do not skip paths inside folders whose names start with "_".
            # The script extracts archives under an internal folder named
            # "_extracted_archives", so filtering such paths would hide all
            # newly extracted Phase 2 results.
            try:
                run_data = safe_read_json(run_json_path)
            except Exception as exc:
                records.append({
                    "path": str(run_json_path),
                    "status": "bad_json",
                    "message": str(exc),
                })
                continue

            run_name = str(run_data.get("run_name") or run_json_path.name.split(".")[0])
            run_id = extract_run_id(run_data, run_json_path)
            labels_full = list(run_data.get("labels", []))
            labels_cmp = comparison_labels(labels_full, drop_1960s=drop_1960s)
            if len(labels_cmp) < 2:
                records.append({
                    "path": str(run_json_path),
                    "status": "skipped",
                    "message": "fewer than two comparison labels",
                })
                continue

            missing = []
            for suffix in ESSENTIAL_PHASE2_SUFFIXES:
                expected = companion_file(run_json_path, run_name, suffix)
                if not expected.exists():
                    missing.append(expected.name)
            optional_missing = []
            for suffix in OPTIONAL_PHASE2_SUFFIXES:
                expected = companion_file(run_json_path, run_name, suffix)
                if not expected.exists():
                    optional_missing.append(expected.name)

            field_path = companion_file(run_json_path, run_name, "field_summary.csv")
            target_path = companion_file(run_json_path, run_name, "target_axis_scores.csv")
            digest_bits = []
            for p in [field_path, target_path]:
                if p.exists():
                    digest_bits.append(md5_file(p))
            digest = "-".join(digest_bits) if digest_bits else "no_digest"

            canonical, include_main, notes = infer_canonical_run(run_id, labels_cmp, run_name)
            seed = infer_seed(run_id)
            axes = [a.get("axis_id", "") for a in run_data.get("axes", []) if isinstance(a, dict)]
            targets = list(run_data.get("targets", []))
            phase2_run = Phase2Run(
                analysis_id=canonical,
                canonical_run=canonical,
                run_name=run_name,
                phase2_dir=run_json_path.parent,
                run_json_path=run_json_path,
                run_id=run_id,
                balance_type=infer_balance_type(run_id),
                genres=infer_genres_from_run_id(run_id),
                seed=seed,
                labels_full=labels_full,
                labels_for_comparison=labels_cmp,
                start_label=labels_cmp[0],
                end_label=labels_cmp[-1],
                config_path=str(run_data.get("config", "")),
                phase1_ready_json=str(run_data.get("phase1_ready_json", "")),
                aligned_root=str(run_data.get("aligned_root", "")),
                targets=targets,
                axes=axes,
                include_in_main_table=include_main,
                notes=notes,
            )
            records.append({
                "path": str(run_json_path),
                "status": "ok" if not missing else "missing_essential",
                "run_id": run_id,
                "run_name": run_name,
                "canonical_run": canonical,
                "missing_essential": ";".join(missing),
                "missing_optional": ";".join(optional_missing),
                "digest": digest,
            })
            if not missing:
                candidates.append((phase2_run, run_data, digest))

    # Deduplicate exact duplicates first.
    dedup: Dict[Tuple[str, str, str], Tuple[Phase2Run, Dict[str, Any], str]] = {}
    for item in candidates:
        run, run_data, digest = item
        key = (run.run_id, run.run_name, digest)
        if key not in dedup:
            dedup[key] = item
        else:
            # Prefer main config1 folder over copies under balanced_run_s42, if present.
            old = dedup[key][0]
            old_path = str(old.run_json_path)
            new_path = str(run.run_json_path)
            if "sem_axis_upload" in new_path and "sem_axis_upload" not in old_path:
                dedup[key] = item

    # Ensure analysis_id is unique.
    counts: Dict[str, int] = {}
    runs: List[Phase2Run] = []
    for run, run_data, digest in sorted(dedup.values(), key=lambda x: (x[0].canonical_run, str(x[0].run_json_path))):
        counts[run.canonical_run] = counts.get(run.canonical_run, 0) + 1
        if counts[run.canonical_run] > 1:
            run.analysis_id = f"{run.canonical_run}__dup{counts[run.canonical_run]}"
        runs.append(run)

    return runs, pd.DataFrame(records)


def read_phase2_csv(run: Phase2Run, suffix: str) -> Optional[pd.DataFrame]:
    path = companion_file(run.run_json_path, run.run_name, suffix)
    if not path.exists():
        return None
    df = safe_read_csv(path)
    df.insert(0, "analysis_id", run.analysis_id)
    df.insert(1, "canonical_run", run.canonical_run)
    df.insert(2, "run_id", run.run_id)
    df.insert(3, "source_file", str(path))
    return df


def summarize_field(run: Phase2Run) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = read_phase2_csv(run, "field_summary.csv")
    if df is None:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    raw = df.copy()
    for axis_id, g in df.groupby("axis_id", sort=False):
        start = g[g["label"] == run.start_label]
        end = g[g["label"] == run.end_label]
        if start.empty or end.empty:
            continue
        s = start.iloc[0]
        e = end.iloc[0]
        rows.append({
            "analysis_id": run.analysis_id,
            "canonical_run": run.canonical_run,
            "run_id": run.run_id,
            "axis_id": axis_id,
            "axis_label": s.get("axis_label", axis_id),
            "start_label": run.start_label,
            "end_label": run.end_label,
            "start_mean_score": s.get("mean_score"),
            "end_mean_score": e.get("mean_score"),
            "delta_end_minus_start": e.get("mean_score") - s.get("mean_score"),
            "start_target_count": s.get("target_count"),
            "end_target_count": e.get("target_count"),
            "include_in_main_table": run.include_in_main_table,
            "notes": run.notes,
        })
    return pd.DataFrame(rows), raw


def summarize_targets(run: Phase2Run) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = read_phase2_csv(run, "target_axis_scores.csv")
    if df is None:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    for (axis_id, target), g in df.groupby(["axis_id", "target"], sort=False):
        start = g[g["label"] == run.start_label]
        end = g[g["label"] == run.end_label]
        if start.empty or end.empty:
            continue
        s = start.iloc[0]
        e = end.iloc[0]
        rows.append({
            "analysis_id": run.analysis_id,
            "canonical_run": run.canonical_run,
            "run_id": run.run_id,
            "axis_id": axis_id,
            "axis_label": s.get("axis_label", axis_id),
            "target": target,
            "start_label": run.start_label,
            "end_label": run.end_label,
            "start_score": s.get("score"),
            "end_score": e.get("score"),
            "delta_end_minus_start": e.get("score") - s.get("score"),
            "include_in_main_table": run.include_in_main_table,
        })
    return pd.DataFrame(rows), df


def summarize_pairs(run: Phase2Run) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = read_phase2_csv(run, "pairwise_similarity_timeseries.csv")
    if df is None:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    for pair_label, g in df.groupby("pair_label", sort=False):
        start = g[g["label"] == run.start_label]
        end = g[g["label"] == run.end_label]
        if start.empty or end.empty:
            continue
        s = start.iloc[0]
        e = end.iloc[0]
        rows.append({
            "analysis_id": run.analysis_id,
            "canonical_run": run.canonical_run,
            "run_id": run.run_id,
            "pair_label": pair_label,
            "word1": s.get("word1"),
            "word2": s.get("word2"),
            "start_label": run.start_label,
            "end_label": run.end_label,
            "start_similarity": s.get("similarity"),
            "end_similarity": e.get("similarity"),
            "delta_end_minus_start": e.get("similarity") - s.get("similarity"),
            "is_key_pair": pair_label in IMPORTANT_PAIRS,
            "include_in_main_table": run.include_in_main_table,
        })
    return pd.DataFrame(rows), df


def reconstruct_axis_anchor_coverage(run: Phase2Run) -> pd.DataFrame:
    path = companion_file(run.run_json_path, run.run_name, "axes_by_label.json")
    if not path.exists():
        return pd.DataFrame()
    data = safe_read_json(path)
    rows = []
    axes = data.get("axes", {})
    for axis_id, axis_data in axes.items():
        labels = axis_data.get("labels", {})
        for label, lab_data in labels.items():
            pos = lab_data.get("positive_anchors_used", []) or []
            neg = lab_data.get("negative_anchors_used", []) or []
            rows.append({
                "analysis_id": run.analysis_id,
                "canonical_run": run.canonical_run,
                "run_id": run.run_id,
                "axis_id": axis_id,
                "axis_label": axis_data.get("label", axis_id),
                "label": label,
                "positive_anchors_used_n": len(pos),
                "negative_anchors_used_n": len(neg),
                "positive_anchors_used": ",".join(pos),
                "negative_anchors_used": ",".join(neg),
                "axis_norm": lab_data.get("axis_norm"),
                "positive_centroid_norm": lab_data.get("positive_centroid_norm"),
                "negative_centroid_norm": lab_data.get("negative_centroid_norm"),
            })
    return pd.DataFrame(rows)


def reconstruct_target_coverage(run: Phase2Run) -> pd.DataFrame:
    df = read_phase2_csv(run, "target_axis_scores.csv")
    if df is None:
        return pd.DataFrame()
    rows = []
    for (label, target), g in df.groupby(["label", "target"], sort=False):
        axes_scored = sorted(g["axis_id"].dropna().unique().tolist())
        rows.append({
            "analysis_id": run.analysis_id,
            "canonical_run": run.canonical_run,
            "run_id": run.run_id,
            "label": label,
            "target": target,
            "present_in_scored_axes": len(axes_scored) > 0,
            "axes_scored_n": len(axes_scored),
            "axes_scored": ",".join(axes_scored),
        })
    return pd.DataFrame(rows)


def find_bundle_root(run: Phase2Run, global_roots: Sequence[Path]) -> Path:
    # Use nearest ancestor containing a Phase 1-ish folder/file if possible.
    p = run.phase2_dir
    for anc in [p] + list(p.parents):
        if anc in global_roots:
            return anc
        child_names = {c.name.lower() for c in anc.iterdir()} if anc.exists() and anc.is_dir() else set()
        joined = " ".join(child_names)
        if any(k in joined for k in ["corpus", "align", "displacement", "training", "sgns"]):
            # Avoid returning the immediate config folder that only contains phase2 files.
            if anc != run.phase2_dir:
                return anc
    return run.phase2_dir.parent


def first_file_under(root: Path, filename: str, prefer_terms: Sequence[str] = ()) -> Optional[Path]:
    matches = sorted(root.rglob(filename))
    if not matches:
        return None
    if prefer_terms:
        preferred = [p for p in matches if any(term.lower() in str(p).lower() for term in prefer_terms)]
        if preferred:
            return sorted(preferred, key=lambda x: len(str(x)))[0]
    return sorted(matches, key=lambda x: len(str(x)))[0]


def summarize_bin_table(path: Optional[Path], labels_cmp: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if path is None or not path.exists():
        return out
    try:
        df = safe_read_csv(path)
    except Exception:
        return out
    label_col = "bin_label" if "bin_label" in df.columns else "label" if "label" in df.columns else None
    if label_col:
        df = df[df[label_col].isin(labels_cmp)].copy()
    if df.empty:
        return out
    token_col = "tokens" if "tokens" in df.columns else "token_total" if "token_total" in df.columns else None
    song_col = "songs" if "songs" in df.columns else None
    vocab_col = "vocab_size" if "vocab_size" in df.columns else None
    if token_col:
        vals = pd.to_numeric(df[token_col], errors="coerce").dropna()
        if not vals.empty:
            out.update({
                "tokens_min": float(vals.min()),
                "tokens_max": float(vals.max()),
                "tokens_mean": float(vals.mean()),
                "tokens_max_min_ratio": float(vals.max() / vals.min()) if vals.min() else math.nan,
            })
    if song_col:
        vals = pd.to_numeric(df[song_col], errors="coerce").dropna()
        if not vals.empty:
            out.update({
                "songs_min": float(vals.min()),
                "songs_max": float(vals.max()),
                "songs_mean": float(vals.mean()),
                "songs_max_min_ratio": float(vals.max() / vals.min()) if vals.min() else math.nan,
            })
    if vocab_col:
        vals = pd.to_numeric(df[vocab_col], errors="coerce").dropna()
        if not vals.empty:
            out.update({
                "prep_vocab_min": float(vals.min()),
                "prep_vocab_max": float(vals.max()),
                "prep_vocab_mean": float(vals.mean()),
            })
    out["bin_summary_source"] = str(path)
    return out


def summarize_training_summaries(bundle_root: Path, labels_cmp: Sequence[str]) -> Dict[str, Any]:
    rows = []
    for lab in labels_cmp:
        matches = sorted(bundle_root.rglob(f"{lab}.summary.json"))
        for p in matches:
            # Prefer training summaries by requiring common training keys.
            try:
                d = safe_read_json(p)
            except Exception:
                continue
            if "vocab_size_after_min_count" in d or "corpus_total_words_seen_by_gensim" in d:
                rows.append({
                    "label": lab,
                    "tokens": d.get("corpus_total_words_seen_by_gensim") or d.get("raw_stats", {}).get("token_count"),
                    "vocab_size_after_min_count": d.get("vocab_size_after_min_count"),
                    "training_seconds": d.get("training_seconds"),
                    "source": str(p),
                })
                break
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    out: Dict[str, Any] = {}
    if "tokens" in df:
        vals = pd.to_numeric(df["tokens"], errors="coerce").dropna()
        if not vals.empty:
            out.update({
                "training_tokens_min": float(vals.min()),
                "training_tokens_max": float(vals.max()),
                "training_tokens_mean": float(vals.mean()),
                "training_tokens_max_min_ratio": float(vals.max() / vals.min()) if vals.min() else math.nan,
            })
    if "vocab_size_after_min_count" in df:
        vals = pd.to_numeric(df["vocab_size_after_min_count"], errors="coerce").dropna()
        if not vals.empty:
            out.update({
                "training_vocab_min": float(vals.min()),
                "training_vocab_max": float(vals.max()),
                "training_vocab_mean": float(vals.mean()),
            })
    if "training_seconds" in df:
        vals = pd.to_numeric(df["training_seconds"], errors="coerce").dropna()
        if not vals.empty:
            out["training_seconds_total"] = float(vals.sum())
    out["training_summary_sources"] = "|".join(df["source"].tolist())
    return out


def summarize_alignment(bundle_root: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    diag_paths = sorted(bundle_root.rglob("*.diagnostics.json"))
    if not diag_paths:
        return out
    before = []
    after = []
    ortho = []
    shared = []
    for p in diag_paths:
        try:
            d = safe_read_json(p)
        except Exception:
            continue
        he = d.get("heldout_eval") or d.get("fit_eval") or {}
        cb = he.get("cosine_before", {}).get("mean")
        ca = he.get("cosine_after", {}).get("mean")
        oe = d.get("objective_space", {}).get("rotation_orthogonality_error_fro")
        esw = d.get("eligible_shared_words")
        if cb is not None:
            before.append(float(cb))
        if ca is not None:
            after.append(float(ca))
        if oe is not None:
            ortho.append(float(oe))
        if esw is not None:
            shared.append(float(esw))
    if before:
        out["alignment_cos_before_mean"] = float(pd.Series(before).mean())
    if after:
        out["alignment_cos_after_mean"] = float(pd.Series(after).mean())
    if after and before:
        out["alignment_cos_gain_mean"] = float(pd.Series(after).mean() - pd.Series(before).mean())
    if ortho:
        out["alignment_orthogonality_error_max"] = float(pd.Series(ortho).max())
    if shared:
        out["alignment_shared_words_min"] = float(pd.Series(shared).min())
        out["alignment_shared_words_mean"] = float(pd.Series(shared).mean())
    out["alignment_pair_reports_n"] = len(diag_paths)
    return out


def build_run_design(runs: Sequence[Phase2Run], global_roots: Sequence[Path]) -> pd.DataFrame:
    rows = []
    for run in runs:
        bundle_root = find_bundle_root(run, global_roots)
        bin_summary = first_file_under(bundle_root, "bin_summary.csv", prefer_terms=["corpus", "prep", "preparation"])
        row = {
            "analysis_id": run.analysis_id,
            "canonical_run": run.canonical_run,
            "run_id": run.run_id,
            "run_name": run.run_name,
            "years_compared": f"{run.start_label} to {run.end_label}",
            "labels_full": ",".join(run.labels_full),
            "labels_for_comparison": ",".join(run.labels_for_comparison),
            "balance_type": run.balance_type,
            "genres": run.genres,
            "seed": run.seed,
            "targets": ",".join(run.targets),
            "axes": ",".join(run.axes),
            "phase2_dir": str(run.phase2_dir),
            "bundle_root": str(bundle_root),
            "include_in_main_table": run.include_in_main_table,
            "notes": run.notes,
        }
        row.update(summarize_bin_table(bin_summary, run.labels_for_comparison))
        row.update(summarize_training_summaries(bundle_root, run.labels_for_comparison))
        row.update(summarize_alignment(bundle_root))
        rows.append(row)
    return pd.DataFrame(rows)


def sign(x: Any) -> int:
    try:
        x = float(x)
    except Exception:
        return 0
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def pearson_safe(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    mask = a.notna() & b.notna()
    if mask.sum() < 2:
        return math.nan
    if a[mask].nunique() < 2 or b[mask].nunique() < 2:
        return math.nan
    return float(a[mask].corr(b[mask]))


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return math.nan
    return len(sa & sb) / len(sa | sb) if (sa | sb) else math.nan


def compare_seed_pair(
    name: str,
    run_a: Phase2Run,
    run_b: Phase2Run,
    target_raw: pd.DataFrame,
    field_summary: pd.DataFrame,
    target_delta: pd.DataFrame,
    pair_delta: pd.DataFrame,
    neighbors_raw: pd.DataFrame,
) -> Dict[str, Any]:
    rows: Dict[str, Any] = {
        "comparison": name,
        "run_a": run_a.analysis_id,
        "run_b": run_b.analysis_id,
    }
    a = target_raw[target_raw["analysis_id"] == run_a.analysis_id]
    b = target_raw[target_raw["analysis_id"] == run_b.analysis_id]
    merge_keys = ["label", "axis_id", "target"]
    m = a.merge(b, on=merge_keys, suffixes=("_a", "_b"))
    if not m.empty:
        rows["target_axis_scores_n"] = len(m)
        rows["target_axis_score_pearson_r"] = pearson_safe(m["score_a"], m["score_b"])
        rows["target_axis_score_mae"] = float((m["score_a"] - m["score_b"]).abs().mean())
    # By-decade MAE/R can be useful as a compact text field.
    by_label_bits = []
    for label, g in m.groupby("label", sort=False):
        by_label_bits.append(
            f"{label}:r={pearson_safe(g['score_a'], g['score_b']):.3f},mae={(g['score_a']-g['score_b']).abs().mean():.3f}"
        )
    rows["by_label_score_stability"] = "; ".join(by_label_bits)

    fd_a = field_summary[field_summary["analysis_id"] == run_a.analysis_id]
    fd_b = field_summary[field_summary["analysis_id"] == run_b.analysis_id]
    fm = fd_a.merge(fd_b, on="axis_id", suffixes=("_a", "_b"))
    if not fm.empty:
        rows["field_delta_sign_agreement"] = int(
            (fm["delta_end_minus_start_a"].map(sign) == fm["delta_end_minus_start_b"].map(sign)).sum()
        )
        rows["field_delta_axes_n"] = len(fm)
        rows["field_delta_pearson_r"] = pearson_safe(fm["delta_end_minus_start_a"], fm["delta_end_minus_start_b"])

    td_a = target_delta[target_delta["analysis_id"] == run_a.analysis_id]
    td_b = target_delta[target_delta["analysis_id"] == run_b.analysis_id]
    tm = td_a.merge(td_b, on=["axis_id", "target"], suffixes=("_a", "_b"))
    if not tm.empty:
        rows["target_delta_sign_agreement"] = int(
            (tm["delta_end_minus_start_a"].map(sign) == tm["delta_end_minus_start_b"].map(sign)).sum()
        )
        rows["target_delta_cases_n"] = len(tm)
        rows["target_delta_pearson_r"] = pearson_safe(tm["delta_end_minus_start_a"], tm["delta_end_minus_start_b"])

    pd_a = pair_delta[pair_delta["analysis_id"] == run_a.analysis_id]
    pd_b = pair_delta[pair_delta["analysis_id"] == run_b.analysis_id]
    pm = pd_a.merge(pd_b, on="pair_label", suffixes=("_a", "_b"))
    if not pm.empty:
        rows["pairwise_delta_sign_agreement"] = int(
            (pm["delta_end_minus_start_a"].map(sign) == pm["delta_end_minus_start_b"].map(sign)).sum()
        )
        rows["pairwise_delta_pairs_n"] = len(pm)
        rows["pairwise_delta_pearson_r"] = pearson_safe(pm["delta_end_minus_start_a"], pm["delta_end_minus_start_b"])

    nb_a = neighbors_raw[neighbors_raw["analysis_id"] == run_a.analysis_id]
    nb_b = neighbors_raw[neighbors_raw["analysis_id"] == run_b.analysis_id]
    if not nb_a.empty and not nb_b.empty:
        jac_vals = []
        for key, ga in nb_a.groupby(["label", "target"], sort=False):
            gb = nb_b[(nb_b["label"] == key[0]) & (nb_b["target"] == key[1])]
            if gb.empty:
                continue
            jac_vals.append(jaccard(ga["neighbor"].dropna().astype(str), gb["neighbor"].dropna().astype(str)))
        if jac_vals:
            rows["neighbor_jaccard_mean"] = float(pd.Series(jac_vals).mean())
            rows["neighbor_jaccard_min"] = float(pd.Series(jac_vals).min())
            rows["neighbor_jaccard_max"] = float(pd.Series(jac_vals).max())
            rows["neighbor_jaccard_cases_n"] = len(jac_vals)
    return rows


def build_seed_reproducibility(
    runs: Sequence[Phase2Run],
    target_raw: pd.DataFrame,
    field_summary: pd.DataFrame,
    target_delta: pd.DataFrame,
    pair_delta: pd.DataFrame,
    neighbors_raw: pd.DataFrame,
) -> pd.DataFrame:
    by_canon = {r.canonical_run: r for r in runs}
    comparisons = []
    pairs = [
        ("size_balanced_seed42_vs_seed47", "size_balanced_seed42", "size_balanced_seed47"),
        ("genre4_70s_seed42_vs_seed47", "genre4_70s_seed42", "genre4_70s_seed47"),
    ]
    for name, a_name, b_name in pairs:
        if a_name in by_canon and b_name in by_canon:
            comparisons.append(compare_seed_pair(
                name, by_canon[a_name], by_canon[b_name], target_raw, field_summary,
                target_delta, pair_delta, neighbors_raw
            ))
    return pd.DataFrame(comparisons)



def _safe_archive_name(name: str) -> str:
    """Normalize one archive member component while preserving readability."""
    name = name.replace("\\", "/").split("/")[-1]
    return normalize_name(name)


def safe_extract_zip_unique(zpath: Path, dest: Path) -> Dict[str, Any]:
    """Extract a zip archive without allowing duplicate member paths to overwrite.

    This matters for these ablation bundles because several runs reuse names like
    config3.run.json. If two archive members accidentally have the same path, the
    standard ZipFile.extractall() silently overwrites the earlier file. Here each
    archive is extracted into its own folder and duplicate member paths receive a
    __dupN suffix before the file extension.
    """
    stats: Dict[str, Any] = {
        "archive_members_total": 0,
        "files_extracted": 0,
        "directories_extracted": 0,
        "duplicate_member_paths": 0,
    }
    seen_paths: Dict[str, int] = {}
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or raw_name.endswith("/"):
                stats["archive_members_total"] += 1
                # Still create directory when safe.
                parts = [normalize_name(part) for part in raw_name.split("/") if part and part not in {".", ".."}]
                if parts:
                    (dest.joinpath(*parts)).mkdir(parents=True, exist_ok=True)
                    stats["directories_extracted"] += 1
                continue

            stats["archive_members_total"] += 1
            parts = [normalize_name(part) for part in raw_name.split("/") if part and part not in {".", ".."}]
            if not parts:
                continue
            rel = Path(*parts)
            rel_key = rel.as_posix().lower()
            dup_index = seen_paths.get(rel_key, 0)
            seen_paths[rel_key] = dup_index + 1
            if dup_index > 0:
                stats["duplicate_member_paths"] += 1
                stem = rel.stem
                suffix = rel.suffix
                rel = rel.with_name(f"{stem}__dup{dup_index + 1}{suffix}")

            out_path = dest / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            stats["files_extracted"] += 1
    return stats

def test_and_extract_zips(root: Path, out_dir: Path, enabled: bool) -> Tuple[List[Path], pd.DataFrame]:
    records = []
    extracted_roots = []
    if not enabled:
        return extracted_roots, pd.DataFrame(records)
    extract_base = out_dir / "_extracted_archives"
    extract_base.mkdir(parents=True, exist_ok=True)
    for zpath in sorted(root.rglob("*.zip")):
        if out_dir in zpath.parents:
            continue
        record = {"archive": str(zpath), "status": "unknown", "extracted_to": ""}
        try:
            with zipfile.ZipFile(zpath) as zf:
                bad = zf.testzip()
                if bad:
                    record["status"] = "bad_member"
                    record["message"] = bad
                    records.append(record)
                    continue
                dest = extract_base / normalize_name(zpath.stem)
                if dest.exists():
                    shutil.rmtree(dest)
                extract_stats = safe_extract_zip_unique(zpath, dest)
                record.update(extract_stats)
                record["status"] = "ok"
                record["extracted_to"] = str(dest)
                extracted_roots.append(dest)
        except Exception as exc:
            record["status"] = "error"
            record["message"] = str(exc)
        records.append(record)
    return extracted_roots, pd.DataFrame(records)


def write_outputs(out_dir: Path, tables: Dict[str, pd.DataFrame], make_excel: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
    if make_excel:
        try:
            with pd.ExcelWriter(out_dir / "ablation_comparison_workbook.xlsx", engine="openpyxl") as writer:
                for name, df in tables.items():
                    sheet_name = name[:31]
                    df.to_excel(writer, sheet_name=sheet_name, index=False)
        except Exception as exc:
            print(f"[warning] Could not write Excel workbook: {exc}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ablation comparison tables from project outputs.")
    parser.add_argument("--root", type=Path, action="append", default=None,
                        help="Root folder to scan. Can be repeated. Default: current directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("ablation_comparison_outputs"),
                        help="Output directory for CSV tables.")
    parser.add_argument("--extract-zips", action="store_true",
                        help="Test and extract zip archives found under --root before scanning.")
    parser.add_argument("--keep-1960s", action="store_true",
                        help="Keep 1960s in comparison summaries. Default drops 1960s when present.")
    parser.add_argument("--no-excel", action="store_true",
                        help="Do not write ablation_comparison_workbook.xlsx.")
    args = parser.parse_args()

    roots = args.root or [Path.cwd()]
    roots = [r.resolve() for r in roots]
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scan_roots = list(roots)
    zip_tables = []
    for root in roots:
        extracted, zip_report = test_and_extract_zips(root, out_dir, enabled=args.extract_zips)
        scan_roots.extend(extracted)
        if not zip_report.empty:
            zip_tables.append(zip_report)
    zip_integrity = pd.concat(zip_tables, ignore_index=True) if zip_tables else pd.DataFrame()

    runs, integrity = find_phase2_runs(scan_roots, drop_1960s=not args.keep_1960s)
    if not runs:
        print("No complete Phase 2 runs found. Check --root and archive extraction.", file=sys.stderr)
        write_outputs(out_dir, {
            "zip_integrity": zip_integrity,
            "phase2_integrity_report": integrity,
        }, make_excel=not args.no_excel)
        return 1

    field_summaries = []
    field_raws = []
    target_deltas = []
    target_raws = []
    pair_deltas = []
    pair_raws = []
    anchor_covs = []
    target_covs = []
    neighbor_raws = []

    for run in runs:
        fs, fr = summarize_field(run)
        if not fs.empty:
            field_summaries.append(fs)
        if not fr.empty:
            field_raws.append(fr)

        td, tr = summarize_targets(run)
        if not td.empty:
            target_deltas.append(td)
        if not tr.empty:
            target_raws.append(tr)

        pdlt, praw = summarize_pairs(run)
        if not pdlt.empty:
            pair_deltas.append(pdlt)
        if not praw.empty:
            pair_raws.append(praw)

        ac = reconstruct_axis_anchor_coverage(run)
        if not ac.empty:
            anchor_covs.append(ac)
        tc = reconstruct_target_coverage(run)
        if not tc.empty:
            target_covs.append(tc)
        nb = read_phase2_csv(run, "target_neighbors.csv")
        if nb is not None and not nb.empty:
            neighbor_raws.append(nb)

    run_design = build_run_design(runs, scan_roots)
    field_summary = pd.concat(field_summaries, ignore_index=True) if field_summaries else pd.DataFrame()
    field_raw = pd.concat(field_raws, ignore_index=True) if field_raws else pd.DataFrame()
    target_delta = pd.concat(target_deltas, ignore_index=True) if target_deltas else pd.DataFrame()
    target_raw = pd.concat(target_raws, ignore_index=True) if target_raws else pd.DataFrame()
    pair_delta = pd.concat(pair_deltas, ignore_index=True) if pair_deltas else pd.DataFrame()
    pair_raw = pd.concat(pair_raws, ignore_index=True) if pair_raws else pd.DataFrame()
    anchor_coverage = pd.concat(anchor_covs, ignore_index=True) if anchor_covs else pd.DataFrame()
    target_coverage = pd.concat(target_covs, ignore_index=True) if target_covs else pd.DataFrame()
    neighbor_raw = pd.concat(neighbor_raws, ignore_index=True) if neighbor_raws else pd.DataFrame()

    # Compact report-oriented subsets.
    main_run_design = run_design[run_design.get("include_in_main_table", False) == True].copy() if not run_design.empty else pd.DataFrame()
    main_field_summary = field_summary[field_summary.get("include_in_main_table", False) == True].copy() if not field_summary.empty else pd.DataFrame()
    romance_target_summary = target_delta[target_delta.get("axis_id", "") == "romance_vs_desire"].copy() if not target_delta.empty else pd.DataFrame()
    key_pair_summary = pair_delta[pair_delta.get("is_key_pair", False) == True].copy() if not pair_delta.empty else pd.DataFrame()

    seed_repro = build_seed_reproducibility(
        runs, target_raw, field_summary, target_delta, pair_delta, neighbor_raw
    )

    tables = {
        "zip_integrity": zip_integrity,
        "phase2_integrity_report": integrity,
        "run_design_all": run_design,
        "run_design_main": main_run_design,
        "field_axis_summary": field_summary,
        "field_axis_raw_long": field_raw,
        "target_axis_delta": target_delta,
        "romance_target_summary": romance_target_summary,
        "pairwise_delta": pair_delta,
        "key_pairwise_cohesion": key_pair_summary,
        "seed_reproducibility": seed_repro,
        "axis_anchor_coverage_reconstructed": anchor_coverage,
        "target_coverage_reconstructed": target_coverage,
        "pairwise_timeseries_raw": pair_raw,
        "target_axis_scores_raw": target_raw,
    }
    write_outputs(out_dir, tables, make_excel=not args.no_excel)

    print(f"Found {len(runs)} complete Phase 2 run(s).")
    print(f"Wrote tables to: {out_dir}")
    print("Main outputs:")
    for name in ["run_design_main", "field_axis_summary", "romance_target_summary", "key_pairwise_cohesion", "seed_reproducibility"]:
        print(f"  - {out_dir / (name + '.csv')}")
    if not args.no_excel:
        print(f"  - {out_dir / 'ablation_comparison_workbook.xlsx'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
