#!/usr/bin/env python3
from __future__ import annotations

"""
Audit per-bin token frequencies for all target and anchor words in one or more
semantic-axis config JSON files.

The script is designed for this project's Phase 1 corpus-preparation outputs.
It counts words directly from the already-tokenized training files:

    results/phase1/corpus_preparation_and_exploration/<RUN_ID>/sentences_by_bin/*.txt.gz

Because those files are written as whitespace-separated final tokens by
corpus_preparation_and_exploration.py, this script counts with line.split()
rather than re-tokenizing with a regex. This makes the audit consistent with
the tokens used to train SGNS/Word2Vec models.

Example usage from the Project folder:

    uv run --project .. python local_scripts/audit_config_word_counts.py `
      --configs results/phase2/semantic_axes_preparation/semantic_axes_config5.json results/phase2/semantic_axes_preparation/semantic_axes_config6.json `
      --run pop=results/phase1/corpus_preparation_and_exploration/1970_1980_1990_2000_2010_2020__within_genre_pop_full_seed47 `
      --run rock=results/phase1/corpus_preparation_and_exploration/1970_1980_1990_2000_2010_2020__within_genre_rock_full_seed47 `
      --output-dir results/audits `
      --prefix config5_config6_word_counts
"""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


def strip_json_line_comments(text: str) -> str:
    """Remove // comments outside strings, enough for JSON-with-comments configs."""
    out_lines: list[str] = []
    for line in text.splitlines():
        in_string = False
        escaped = False
        cut_at: int | None = None
        i = 0
        while i < len(line):
            ch = line[i]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = not in_string
            elif not in_string and ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                cut_at = i
                break
            i += 1
        if cut_at is not None:
            line = line[:cut_at]
        if line.strip():
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def load_json_config(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    cleaned = strip_json_line_comments(raw)
    return json.loads(cleaned)


def config_label_from_path(path: Path) -> str:
    name = path.stem
    for prefix in ("semantic_axes_", "semantic_axis_", "axes_"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name


def load_config_inventory(config_paths: list[Path]) -> list[dict[str, str]]:
    """Return one row per config-role-axis-pole-word occurrence."""
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str, str]] = set()

    for path in config_paths:
        cfg = load_json_config(path)
        cfg_label = config_label_from_path(path)
        min_count = str(cfg.get("settings", {}).get("min_count", ""))

        for word in cfg.get("targets", []):
            if not isinstance(word, str):
                continue
            word_norm = word.strip().lower()
            if not word_norm:
                continue
            key = (cfg_label, "target", "", "", word_norm)
            if key not in seen:
                seen.add(key)
                rows.append(
                    {
                        "config": cfg_label,
                        "config_min_count": min_count,
                        "role": "target",
                        "axis_id": "",
                        "pole": "",
                        "word": word_norm,
                    }
                )

        for axis in cfg.get("axes", []):
            axis_id = str(axis.get("axis_id", ""))
            for field, pole in (("positive_anchors", "positive"), ("negative_anchors", "negative")):
                for word in axis.get(field, []):
                    if not isinstance(word, str):
                        continue
                    word_norm = word.strip().lower()
                    if not word_norm:
                        continue
                    key = (cfg_label, "anchor", axis_id, pole, word_norm)
                    if key not in seen:
                        seen.add(key)
                        rows.append(
                            {
                                "config": cfg_label,
                                "config_min_count": min_count,
                                "role": "anchor",
                                "axis_id": axis_id,
                                "pole": pole,
                                "word": word_norm,
                            }
                        )
    return rows


def parse_run_arg(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise ValueError("--run must have form genre=prep_run_dir")
    genre, path = text.split("=", 1)
    genre = genre.strip()
    path = path.strip().strip('"')
    if not genre:
        raise ValueError("--run genre cannot be empty")
    if not path:
        raise ValueError("--run path cannot be empty")
    return genre, Path(path)


def find_sentence_files(prep_dir: Path) -> list[Path]:
    sent_dir = prep_dir / "sentences_by_bin"
    if not sent_dir.exists():
        raise FileNotFoundError(f"Missing sentences_by_bin folder: {sent_dir}")

    files: list[Path] = []
    for pattern in ("*.txt.gz", "*.txt", "*.jsonl.gz", "*.jsonl"):
        files.extend(sent_dir.glob(pattern))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No sentence files found in {sent_dir}")
    return files


def bin_label_from_sentence_file(path: Path) -> str:
    name = path.name
    for suffix in (".txt.gz", ".jsonl.gz", ".txt", ".jsonl"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def read_bin_summary(prep_dir: Path) -> dict[str, dict[str, str]]:
    path = prep_dir / "bin_summary.csv"
    if not path.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            label = row.get("bin_label") or row.get("label")
            if label:
                out[label] = row
    return out


def get_bin_tokens(bin_summary_row: dict[str, str] | None) -> int | None:
    if not bin_summary_row:
        return None
    for col in ("token_total", "tokens"):
        val = bin_summary_row.get(col)
        if val not in (None, ""):
            try:
                return int(float(val))
            except ValueError:
                pass
    return None


def count_words_in_tokenized_file(path: Path, vocab: set[str]) -> Counter[str]:
    """Count final training tokens by whitespace splitting; no re-tokenization."""
    counts: Counter[str] = Counter()
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            for tok in line.strip().split():
                tok = tok.lower()
                if tok in vocab:
                    counts[tok] += 1
    return counts


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit config target/anchor word counts from tokenized Phase 1 corpora.")
    parser.add_argument("--configs", nargs="+", required=True, help="Semantic-axis config JSON files.")
    parser.add_argument("--run", action="append", required=True, help="Run mapping: genre=prep_run_dir. Repeatable.")
    parser.add_argument("--output-dir", required=True, help="Directory for audit CSV outputs.")
    parser.add_argument("--prefix", default="config_word_counts", help="Output filename prefix.")
    parser.add_argument("--fail-on-missing", action="store_true", help="Fail if any prep run is missing. Default: warn and skip.")
    args = parser.parse_args()

    config_paths = [Path(p) for p in args.configs]
    for p in config_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing config file: {p}")

    inventory_rows = load_config_inventory(config_paths)
    vocab = {row["word"] for row in inventory_rows}
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = [parse_run_arg(x) for x in args.run]

    long_rows: list[dict[str, Any]] = []
    skipped_runs: list[dict[str, str]] = []

    for genre, prep_dir in runs:
        if not prep_dir.exists():
            msg = f"Missing prep run dir: {prep_dir}"
            if args.fail_on_missing:
                raise FileNotFoundError(msg)
            print(f"[warn] {msg}")
            skipped_runs.append({"genre": genre, "prep_run_dir": str(prep_dir), "reason": "missing_prep_run_dir"})
            continue

        try:
            sentence_files = find_sentence_files(prep_dir)
        except FileNotFoundError as exc:
            if args.fail_on_missing:
                raise
            print(f"[warn] {exc}")
            skipped_runs.append({"genre": genre, "prep_run_dir": str(prep_dir), "reason": str(exc)})
            continue

        bin_summary = read_bin_summary(prep_dir)

        for sent_file in sentence_files:
            label = bin_label_from_sentence_file(sent_file)
            print(f"[counting] genre={genre} bin={label} file={sent_file}")
            counts = count_words_in_tokenized_file(sent_file, vocab)
            summary_row = bin_summary.get(label)
            tokens_in_bin = get_bin_tokens(summary_row)
            start_year = summary_row.get("start_year", "") if summary_row else ""
            end_year = summary_row.get("end_year", "") if summary_row else ""
            songs = summary_row.get("songs", "") if summary_row else ""

            for inv in inventory_rows:
                word = inv["word"]
                count = int(counts.get(word, 0))
                per_million: float | str = ""
                if tokens_in_bin and tokens_in_bin > 0:
                    per_million = round(count / tokens_in_bin * 1_000_000, 6)
                long_rows.append(
                    {
                        "genre": genre,
                        "prep_run": prep_dir.name,
                        "prep_run_dir": str(prep_dir),
                        "bin_label": label,
                        "start_year": start_year,
                        "end_year": end_year,
                        "songs": songs,
                        "tokens_in_bin": tokens_in_bin if tokens_in_bin is not None else "",
                        "config": inv["config"],
                        "config_min_count": inv["config_min_count"],
                        "role": inv["role"],
                        "axis_id": inv["axis_id"],
                        "pole": inv["pole"],
                        "word": word,
                        "count": count,
                        "per_million_tokens": per_million,
                        "passes_config_min_count": (
                            count >= int(inv["config_min_count"])
                            if str(inv["config_min_count"]).isdigit()
                            else ""
                        ),
                    }
                )

    long_fields = [
        "genre",
        "prep_run",
        "prep_run_dir",
        "bin_label",
        "start_year",
        "end_year",
        "songs",
        "tokens_in_bin",
        "config",
        "config_min_count",
        "role",
        "axis_id",
        "pole",
        "word",
        "count",
        "per_million_tokens",
        "passes_config_min_count",
    ]
    long_path = output_dir / f"{args.prefix}_long.csv"
    write_csv(long_path, long_rows, long_fields)

    # Inventory table: one row per config-role-axis-pole-word.
    inv_path = output_dir / f"{args.prefix}_inventory.csv"
    write_csv(
        inv_path,
        inventory_rows,
        ["config", "config_min_count", "role", "axis_id", "pole", "word"],
    )

    # Wide counts table: one row per genre/config/role/axis/pole/word, one column per bin.
    grouped: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    all_bins: set[str] = set()
    for row in long_rows:
        key = (row["genre"], row["config"], row["role"], row["axis_id"], row["pole"], row["word"])
        all_bins.add(str(row["bin_label"]))
        if key not in grouped:
            grouped[key] = {
                "genre": row["genre"],
                "config": row["config"],
                "role": row["role"],
                "axis_id": row["axis_id"],
                "pole": row["pole"],
                "word": row["word"],
            }
        grouped[key][str(row["bin_label"])] = row["count"]

    bin_cols = sorted(all_bins)
    wide_rows = list(grouped.values())
    wide_path = output_dir / f"{args.prefix}_wide_counts.csv"
    write_csv(wide_path, wide_rows, ["genre", "config", "role", "axis_id", "pole", "word"] + bin_cols)

    # Min/max by genre/config/word to quickly identify weak words.
    summary_rows: list[dict[str, Any]] = []
    by_word: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in long_rows:
        key = (row["genre"], row["config"], row["role"], row["axis_id"], row["pole"], row["word"])
        by_word[key].append(row)
    for key, rows in sorted(by_word.items()):
        counts = [int(r["count"]) for r in rows]
        min_count = min(counts) if counts else 0
        max_count = max(counts) if counts else 0
        config_min_count = rows[0]["config_min_count"] if rows else ""
        passes_all_bins = all(
            int(r["count"]) >= int(config_min_count)
            for r in rows
            if str(config_min_count).isdigit()
        ) if str(config_min_count).isdigit() else ""
        summary_rows.append(
            {
                "genre": key[0],
                "config": key[1],
                "role": key[2],
                "axis_id": key[3],
                "pole": key[4],
                "word": key[5],
                "bins_seen": len(rows),
                "config_min_count": config_min_count,
                "min_count_observed": min_count,
                "max_count_observed": max_count,
                "passes_all_bins_config_min_count": passes_all_bins,
                "weakest_bins": ";".join(
                    str(r["bin_label"]) for r in rows if int(r["count"]) == min_count
                ),
            }
        )
    summary_path = output_dir / f"{args.prefix}_summary_by_word.csv"
    write_csv(
        summary_path,
        summary_rows,
        [
            "genre",
            "config",
            "role",
            "axis_id",
            "pole",
            "word",
            "bins_seen",
            "config_min_count",
            "min_count_observed",
            "max_count_observed",
            "passes_all_bins_config_min_count",
            "weakest_bins",
        ],
    )

    if skipped_runs:
        write_csv(
            output_dir / f"{args.prefix}_skipped_runs.csv",
            skipped_runs,
            ["genre", "prep_run_dir", "reason"],
        )

    print("[ok] wrote:")
    print(f"  {long_path}")
    print(f"  {wide_path}")
    print(f"  {summary_path}")
    print(f"  {inv_path}")


if __name__ == "__main__":
    main()
