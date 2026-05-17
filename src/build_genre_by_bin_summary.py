#!/usr/bin/env python3
"""
Build a genre-by-time-bin summary table for the lyrics project.

Local-project default use from the Project root:

    python local_scripts/build_genre_by_bin_summary.py

Default inputs/outputs are chosen to match the local repo structure:

    input:  data/*.parquet
    output: results/phase1/corpus_preparation_and_exploration/<bin_edges>/

The script produces one row per (time bin, genre), with absolute song/token
counts and relative shares:

    - within the same decade/bin: genre share inside that bin
    - within the same genre: decade/bin share inside that genre
    - global: share of the full retained corpus

It can either scan parquet files directly, or summarize an already aggregated
CSV if you have one.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None


REQUIRED_COLUMNS = ["title", "artist", "tag", "year", "lyrics"]

HEADER_LINE_RE = re.compile(r"^\[[^\]]+\]\s*$")
INLINE_BRACKET_RE = re.compile(r"\[[^\]]+\]")
MULTISPACE_RE = re.compile(r"\s+")
QUOTE_BOUNDARY_RE = re.compile(r'"\s+"')
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

TRANSLATION_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
)

ONE_CHAR_TOKEN_WHITELIST = {"i", "a"}

FILLER_TOKENS = {
    "ah", "ahh", "ahaha", "ahahaha", "ay", "aye", "ayy",
    "da", "doo", "dum", "eh", "ha", "haha", "hahaha", "hey", "hmm",
    "la", "lala", "lalala", "mhm", "mmm", "mm", "na", "nah", "nahh",
    "oh", "ohh", "ooh", "oohh", "oooh", "uh", "uhh", "um", "whoa",
    "woah", "ya", "yah", "yea", "yeah", "yeahh", "yo",
}

REPEATED_FILLER_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^y+e+a+h+$"), "yeah"),
    (re.compile(r"^y+e+a+$"), "yea"),
    (re.compile(r"^a+h+$"), "ah"),
    (re.compile(r"^o+h+$"), "oh"),
    (re.compile(r"^o+u+h+$"), "ooh"),
    (re.compile(r"^u+h+$"), "uh"),
    (re.compile(r"^n+a+h*$"), "na"),
    (re.compile(r"^l+a+$"), "la"),
    (re.compile(r"^h+a+$"), "ha"),
    (re.compile(r"^h+m+$"), "hmm"),
    (re.compile(r"^m+$"), "mmm"),
    (re.compile(r"^w+h+o+a+$"), "whoa"),
    (re.compile(r"^w+o+a+h+$"), "woah"),
    (re.compile(r"^y+o+$"), "yo"),
    (re.compile(r"^h+e+y+$"), "hey"),
    (re.compile(r"^a+y+e*$"), "aye"),
]


@dataclass(frozen=True)
class BinSpec:
    start: int
    end: int
    label: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a genre-by-bin table with absolute and relative song/token frequencies."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["scan_parquet", "counts", "song_rows"],
        default="scan_parquet",
        help=(
            "scan_parquet reads data/*.parquet directly. counts reads a pre-aggregated "
            "CSV with one row per bin+genre. song_rows reads one row per kept song."
        ),
    )
    parser.add_argument(
        "--input-dir",
        default="data",
        help="Directory containing parquet shards when --mode scan_parquet is used.",
    )
    parser.add_argument(
        "--input-csv",
        default="",
        help="CSV input for --mode counts or --mode song_rows.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help=(
            "Output directory. If omitted, uses "
            "results/phase1/corpus_preparation_and_exploration/<bin_edges>."
        ),
    )
    parser.add_argument(
        "--bin-edges",
        default="1960,1970,1980,1990,2000,2010,2020",
        help="Comma-separated increasing year edges, e.g. 1960,1970,...,2020.",
    )
    parser.add_argument(
        "--sample-n",
        type=int,
        default=0,
        help="If > 0, stop after this many kept songs. Useful for local smoke tests.",
    )
    parser.add_argument(
        "--dedup-adjacent-lines",
        dest="dedup_adjacent_lines",
        action="store_true",
        default=True,
        help="Remove adjacent duplicate lyric lines before counting tokens. Default: on.",
    )
    parser.add_argument(
        "--no-dedup-adjacent-lines",
        dest="dedup_adjacent_lines",
        action="store_false",
        help="Disable adjacent duplicate line removal.",
    )
    parser.add_argument(
        "--normalize-repeated-fillers",
        dest="normalize_repeated_fillers",
        action="store_true",
        default=True,
        help="Normalize elongated filler spellings like yeeaaah -> yeah. Default: on.",
    )
    parser.add_argument(
        "--no-normalize-repeated-fillers",
        dest="normalize_repeated_fillers",
        action="store_false",
        help="Disable repeated-filler normalization.",
    )
    parser.add_argument(
        "--drop-filler-tokens",
        dest="drop_filler_tokens",
        action="store_true",
        default=True,
        help="Drop common lyrical filler tokens such as oh/yeah/la. Default: on.",
    )
    parser.add_argument(
        "--keep-filler-tokens",
        dest="drop_filler_tokens",
        action="store_false",
        help="Keep lyrical filler tokens.",
    )
    parser.add_argument(
        "--drop-one-char-nonwhitelist",
        dest="drop_one_char_nonwhitelist",
        action="store_true",
        default=True,
        help="Drop one-character tokens except i and a. Default: on.",
    )
    parser.add_argument(
        "--keep-one-char-nonwhitelist",
        dest="drop_one_char_nonwhitelist",
        action="store_false",
        help="Keep all one-character tokens.",
    )
    parser.add_argument(
        "--write-xlsx",
        action="store_true",
        help="Also write an Excel workbook with useful pivot sheets.",
    )
    parser.add_argument(
        "--bin-col",
        default="bin_label",
        help="Column containing bin labels in counts/song_rows mode.",
    )
    parser.add_argument(
        "--genre-col",
        default="",
        help="Genre column in counts/song_rows mode. If omitted, tries tag then genre.",
    )
    parser.add_argument(
        "--token-col",
        default="",
        help="Token-count column in song_rows mode. If omitted, tries tokens/token_count/n_tokens.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output files.",
    )
    return parser.parse_args()


def parse_bin_edges(text: str) -> list[BinSpec]:
    edges = [int(part.strip()) for part in text.split(",") if part.strip()]
    if len(edges) < 2:
        raise ValueError("At least two bin edges are required.")
    if edges != sorted(edges) or len(set(edges)) != len(edges):
        raise ValueError("Bin edges must be strictly increasing.")
    return [BinSpec(start, end, f"{start}_{end - 1}") for start, end in zip(edges[:-1], edges[1:])]


def run_id_from_edges(text: str) -> str:
    return "_".join(part.strip() for part in text.split(",") if part.strip())


def assign_bin(year: int, bins: list[BinSpec]) -> BinSpec | None:
    for spec in bins:
        if spec.start <= year < spec.end:
            return spec
    return None


def safe_year(value: object) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return text.translate(TRANSLATION_TABLE)


def normalize_repeated_filler(token: str) -> tuple[str, bool]:
    for pattern, replacement in REPEATED_FILLER_PATTERNS:
        if pattern.fullmatch(token):
            if token != replacement:
                return replacement, True
            return token, False
    return token, False


def prepare_song_token_count(
    lyrics: str,
    dedup_adjacent_lines: bool,
    normalize_repeated_fillers: bool,
    drop_filler_tokens: bool,
    drop_one_char_nonwhitelist: bool,
) -> tuple[int, dict[str, int]]:
    """Return final token count after the same lightweight lyric preparation logic."""
    stats = {
        "repeated_fillers_normalized": 0,
        "filler_tokens_removed": 0,
        "one_char_tokens_dropped": 0,
    }
    text = normalize_text(lyrics)
    text = QUOTE_BOUNDARY_RE.sub("\n", text)
    text = text.replace('"', "")

    raw_nonempty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned_lines: list[str] = []
    for line in raw_nonempty_lines:
        if HEADER_LINE_RE.fullmatch(line):
            continue
        line = INLINE_BRACKET_RE.sub(" ", line)
        line = line.replace('"', "")
        line = MULTISPACE_RE.sub(" ", line).strip()
        if line:
            cleaned_lines.append(line)

    if dedup_adjacent_lines:
        deduped_lines = []
        last_key = None
        for line in cleaned_lines:
            key = line.casefold()
            if key == last_key:
                continue
            deduped_lines.append(line)
            last_key = key
    else:
        deduped_lines = cleaned_lines

    token_count = 0
    for line in deduped_lines:
        for token in TOKEN_RE.findall(line.lower()):
            if normalize_repeated_fillers:
                token, changed = normalize_repeated_filler(token)
                if changed:
                    stats["repeated_fillers_normalized"] += 1
            if drop_one_char_nonwhitelist and len(token) == 1 and token not in ONE_CHAR_TOKEN_WHITELIST:
                stats["one_char_tokens_dropped"] += 1
                continue
            if drop_filler_tokens and token in FILLER_TOKENS:
                stats["filler_tokens_removed"] += 1
                continue
            token_count += 1

    return token_count, stats


def discover_parquet_files(input_dir: str) -> list[Path]:
    path = Path(input_dir)
    if path.is_file():
        if path.suffix.lower() != ".parquet":
            raise ValueError(f"Expected a .parquet file, got: {path}")
        return [path]
    files = sorted(path.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under: {path.resolve()}")
    return files


def first_existing(columns: Iterable[str], candidates: list[str], label: str) -> str:
    available = set(columns)
    for candidate in candidates:
        if candidate in available:
            return candidate
    raise ValueError(f"Could not find {label}. Tried {candidates}. Available: {sorted(available)}")


def scan_parquets_to_counts(args: argparse.Namespace, bins: list[BinSpec]) -> tuple[pd.DataFrame, dict]:
    if pl is None:
        raise ImportError("polars is required for scan_parquet mode. Install it or use --mode counts.")

    files = discover_parquet_files(args.input_dir)
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"songs_abs": 0, "tokens_abs": 0})
    summary = {
        "mode": "scan_parquet",
        "input_dir": str(Path(args.input_dir)),
        "input_files_seen": len(files),
        "rows_seen": 0,
        "rows_missing_required": 0,
        "rows_invalid_year": 0,
        "rows_empty_lyrics": 0,
        "rows_outside_requested_bins": 0,
        "rows_in_requested_bins": 0,
        "rows_kept_for_counts": 0,
        "rows_zero_tokens_after_preparation": 0,
        "global_repeated_fillers_normalized": 0,
        "global_filler_tokens_removed": 0,
        "global_one_char_tokens_dropped": 0,
        "dedup_adjacent_lines": bool(args.dedup_adjacent_lines),
        "normalize_repeated_fillers": bool(args.normalize_repeated_fillers),
        "drop_filler_tokens": bool(args.drop_filler_tokens),
        "drop_one_char_nonwhitelist": bool(args.drop_one_char_nonwhitelist),
        "sample_n": int(args.sample_n),
    }

    stop_early = False
    for file_i, parquet_file in enumerate(files, start=1):
        print(f"[{file_i}/{len(files)}] Reading {parquet_file}", flush=True)
        df = pl.read_parquet(parquet_file, columns=REQUIRED_COLUMNS, use_pyarrow=True)
        for row in df.iter_rows(named=True):
            summary["rows_seen"] += 1
            title = row.get("title")
            artist = row.get("artist")
            tag = row.get("tag")
            year = safe_year(row.get("year"))
            lyrics = row.get("lyrics")

            if title is None or artist is None or tag is None or lyrics is None:
                summary["rows_missing_required"] += 1
                continue
            if year is None:
                summary["rows_invalid_year"] += 1
                continue
            lyrics = str(lyrics)
            if not lyrics.strip():
                summary["rows_empty_lyrics"] += 1
                continue

            spec = assign_bin(year, bins)
            if spec is None:
                summary["rows_outside_requested_bins"] += 1
                continue
            summary["rows_in_requested_bins"] += 1

            token_count, token_stats = prepare_song_token_count(
                lyrics=lyrics,
                dedup_adjacent_lines=args.dedup_adjacent_lines,
                normalize_repeated_fillers=args.normalize_repeated_fillers,
                drop_filler_tokens=args.drop_filler_tokens,
                drop_one_char_nonwhitelist=args.drop_one_char_nonwhitelist,
            )
            summary["global_repeated_fillers_normalized"] += token_stats["repeated_fillers_normalized"]
            summary["global_filler_tokens_removed"] += token_stats["filler_tokens_removed"]
            summary["global_one_char_tokens_dropped"] += token_stats["one_char_tokens_dropped"]

            if token_count <= 0:
                summary["rows_zero_tokens_after_preparation"] += 1
                continue

            genre = str(tag).strip().lower() or "UNKNOWN"
            key = (spec.label, genre)
            counts[key]["songs_abs"] += 1
            counts[key]["tokens_abs"] += int(token_count)
            summary["rows_kept_for_counts"] += 1

            if args.sample_n > 0 and summary["rows_kept_for_counts"] >= args.sample_n:
                stop_early = True
                break
        if stop_early:
            break

    rows = [
        {
            "bin_label": bin_label,
            "genre": genre,
            "songs_abs": vals["songs_abs"],
            "tokens_abs": vals["tokens_abs"],
        }
        for (bin_label, genre), vals in counts.items()
    ]
    return pd.DataFrame(rows), summary


def build_counts_from_csv(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    if not args.input_csv:
        raise ValueError("--input-csv is required when --mode is counts or song_rows.")
    df = pd.read_csv(args.input_csv)
    bin_col = args.bin_col
    if bin_col not in df.columns:
        raise ValueError(f"Missing bin column '{bin_col}'. Available columns: {list(df.columns)}")

    genre_col = args.genre_col or first_existing(df.columns, ["tag", "genre"], "genre column")
    if genre_col not in df.columns:
        raise ValueError(f"Missing genre column '{genre_col}'. Available columns: {list(df.columns)}")

    working = df.copy()
    working[genre_col] = working[genre_col].fillna("UNKNOWN").astype(str).str.strip().str.lower()
    working.loc[working[genre_col] == "", genre_col] = "UNKNOWN"

    if args.mode == "counts":
        for col in ["songs_abs", "tokens_abs"]:
            if col not in working.columns:
                raise ValueError(f"counts mode requires column '{col}'. Available columns: {list(working.columns)}")
        counts = (
            working.groupby([bin_col, genre_col], as_index=False)[["songs_abs", "tokens_abs"]]
            .sum()
            .rename(columns={bin_col: "bin_label", genre_col: "genre"})
        )
    else:
        token_col = args.token_col or first_existing(
            working.columns, ["tokens", "token_count", "n_tokens"], "token-count column"
        )
        working[token_col] = pd.to_numeric(working[token_col], errors="coerce").fillna(0).astype("int64")
        counts = (
            working.groupby([bin_col, genre_col], as_index=False)
            .agg(songs_abs=(token_col, "size"), tokens_abs=(token_col, "sum"))
            .rename(columns={bin_col: "bin_label", genre_col: "genre"})
        )

    summary = {
        "mode": args.mode,
        "input_csv": args.input_csv,
        "input_rows": int(len(df)),
        "output_count_rows": int(len(counts)),
    }
    return counts, summary


def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    den = den.replace({0: pd.NA})
    return (num / den).fillna(0.0)


def add_relative_columns(counts: pd.DataFrame) -> pd.DataFrame:
    out = counts.copy()
    if out.empty:
        raise ValueError("No count rows were produced. Check input data, bins, and filters.")

    out["songs_abs"] = pd.to_numeric(out["songs_abs"], errors="coerce").fillna(0).astype("int64")
    out["tokens_abs"] = pd.to_numeric(out["tokens_abs"], errors="coerce").fillna(0).astype("int64")

    decade_totals = (
        out.groupby("bin_label", as_index=False)
        .agg(decade_songs_total=("songs_abs", "sum"), decade_tokens_total=("tokens_abs", "sum"))
    )
    genre_totals = (
        out.groupby("genre", as_index=False)
        .agg(genre_songs_total=("songs_abs", "sum"), genre_tokens_total=("tokens_abs", "sum"))
    )
    global_songs_total = int(out["songs_abs"].sum())
    global_tokens_total = int(out["tokens_abs"].sum())

    out = out.merge(decade_totals, on="bin_label", how="left")
    out = out.merge(genre_totals, on="genre", how="left")

    out["songs_share_within_decade"] = safe_div(out["songs_abs"], out["decade_songs_total"])
    out["tokens_share_within_decade"] = safe_div(out["tokens_abs"], out["decade_tokens_total"])
    out["songs_share_within_genre_across_decades"] = safe_div(out["songs_abs"], out["genre_songs_total"])
    out["tokens_share_within_genre_across_decades"] = safe_div(out["tokens_abs"], out["genre_tokens_total"])
    out["songs_share_global"] = out["songs_abs"] / global_songs_total if global_songs_total else 0.0
    out["tokens_share_global"] = out["tokens_abs"] / global_tokens_total if global_tokens_total else 0.0
    out["global_songs_total"] = global_songs_total
    out["global_tokens_total"] = global_tokens_total

    ordered_cols = [
        "bin_label",
        "genre",
        "songs_abs",
        "tokens_abs",
        "songs_share_within_decade",
        "tokens_share_within_decade",
        "songs_share_within_genre_across_decades",
        "tokens_share_within_genre_across_decades",
        "songs_share_global",
        "tokens_share_global",
        "decade_songs_total",
        "decade_tokens_total",
        "genre_songs_total",
        "genre_tokens_total",
        "global_songs_total",
        "global_tokens_total",
    ]
    out = out[ordered_cols]
    return out.sort_values(
        ["bin_label", "tokens_abs", "songs_abs", "genre"],
        ascending=[True, False, False, True],
    )


def write_outputs(summary_table: pd.DataFrame, counts: pd.DataFrame, scan_summary: dict, output_dir: Path, write_xlsx: bool, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts_csv = output_dir / "genre_by_bin_counts.csv"
    summary_csv = output_dir / "genre_by_bin_summary.csv"
    summary_json = output_dir / "genre_by_bin_summary_run.json"
    xlsx_path = output_dir / "genre_by_bin_summary.xlsx"

    for path in [counts_csv, summary_csv, summary_json] + ([xlsx_path] if write_xlsx else []):
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")

    counts.to_csv(counts_csv, index=False)
    summary_table.to_csv(summary_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(scan_summary, f, indent=2, ensure_ascii=False)

    if write_xlsx:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            summary_table.to_excel(writer, index=False, sheet_name="summary_long")
            for value_col, sheet in [
                ("tokens_share_within_decade", "token_share_by_decade"),
                ("songs_share_within_decade", "song_share_by_decade"),
                ("tokens_share_within_genre_across_decades", "token_share_by_genre"),
                ("songs_share_within_genre_across_decades", "song_share_by_genre"),
                ("tokens_abs", "tokens_abs"),
                ("songs_abs", "songs_abs"),
            ]:
                pivot = summary_table.pivot(index="genre", columns="bin_label", values=value_col).fillna(0)
                pivot.to_excel(writer, sheet_name=sheet)

    print(f"Wrote counts:  {counts_csv}")
    print(f"Wrote summary: {summary_csv}")
    print(f"Wrote run log: {summary_json}")
    if write_xlsx:
        print(f"Wrote Excel:   {xlsx_path}")


def main() -> None:
    args = parse_args()
    bins = parse_bin_edges(args.bin_edges)
    output_dir = Path(args.output_dir) if args.output_dir else Path("results") / "phase1" / "corpus_preparation_and_exploration" / run_id_from_edges(args.bin_edges)

    if args.mode == "scan_parquet":
        counts, run_summary = scan_parquets_to_counts(args, bins)
    else:
        counts, run_summary = build_counts_from_csv(args)

    run_summary["bin_edges"] = [spec.start for spec in bins] + [bins[-1].end]
    run_summary["bins"] = [spec.__dict__ for spec in bins]
    run_summary["output_dir"] = str(output_dir)

    summary_table = add_relative_columns(counts)
    run_summary["genre_bin_rows"] = int(len(summary_table))
    run_summary["songs_total"] = int(summary_table["songs_abs"].sum())
    run_summary["tokens_total"] = int(summary_table["tokens_abs"].sum())

    write_outputs(
        summary_table=summary_table,
        counts=counts,
        scan_summary=run_summary,
        output_dir=output_dir,
        write_xlsx=args.write_xlsx,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
