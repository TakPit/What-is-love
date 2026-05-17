#!/usr/bin/env python3
"""
Build a genre-by-time-bin summary table WITHOUT re-tokenizing lyrics.

This script assumes you already have either:

1) a song-level manifest, one row per kept song, with columns such as:
   - bin_label OR year
   - tag OR genre
   - token_count OR n_tokens OR tokens_abs

or

2) an already aggregated counts CSV, one row per (bin, genre), with columns such as:
   - bin_label
   - tag OR genre
   - songs_abs
   - tokens_abs

It then writes:
   - genre_by_bin_counts.csv
   - genre_by_bin_summary.csv
   - genre_by_bin_summary_run.json
   - optionally genre_by_bin_summary.xlsx

No lyrics are read and no tokenization is performed.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class BinSpec:
    start: int
    end: int
    label: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate an existing song manifest or counts table into genre-by-bin shares. No re-tokenization."
    )
    parser.add_argument(
        "--input-csv",
        required=True,
        help="Existing song-level manifest or pre-aggregated counts CSV.",
    )
    parser.add_argument(
        "--input-format",
        choices=["auto", "song_rows", "counts"],
        default="auto",
        help=(
            "song_rows = one row per song; counts = one row per bin+genre; "
            "auto infers from columns. Default: auto."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/phase1/corpus_preparation_and_exploration/1960_1970_1980_1990_2000_2010_2020",
        help="Directory where output tables will be written.",
    )
    parser.add_argument(
        "--bin-edges",
        default="1960,1970,1980,1990,2000,2010,2020",
        help="Comma-separated bin edges, used only if the input has year but no bin label.",
    )
    parser.add_argument(
        "--bin-col",
        default="",
        help="Column containing bin labels. If omitted, tries common names.",
    )
    parser.add_argument(
        "--year-col",
        default="",
        help="Year column, used to assign bins when no bin column exists. If omitted, tries common names.",
    )
    parser.add_argument(
        "--genre-col",
        default="",
        help="Genre column. If omitted, tries tag then genre.",
    )
    parser.add_argument(
        "--token-col",
        default="",
        help="Token-count column for song_rows input. If omitted, tries common names.",
    )
    parser.add_argument(
        "--songs-col",
        default="",
        help="Song-count column for counts input. If omitted, tries common names.",
    )
    parser.add_argument(
        "--tokens-col",
        default="",
        help="Token-count column for counts input. If omitted, tries common names.",
    )
    parser.add_argument(
        "--write-xlsx",
        action="store_true",
        help="Also write an Excel workbook with useful pivot sheets.",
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


def first_existing(columns: Iterable[str], candidates: list[str], label: str) -> str:
    available = set(columns)
    for candidate in candidates:
        if candidate in available:
            return candidate
    raise ValueError(f"Could not find {label}. Tried {candidates}. Available: {sorted(available)}")


def infer_input_format(df: pd.DataFrame, requested: str) -> str:
    if requested != "auto":
        return requested
    cols = set(df.columns)
    has_abs_counts = bool(cols.intersection({"songs_abs", "song_count", "n_songs", "songs"})) and bool(
        cols.intersection({"tokens_abs", "token_count", "n_tokens", "tokens_total"})
    )
    has_song_token_col = bool(cols.intersection({"token_count", "n_tokens", "tokens", "tokens_abs"}))
    if has_abs_counts and "songs_abs" in cols:
        return "counts"
    if has_song_token_col:
        return "song_rows"
    raise ValueError(
        "Could not infer input format. Use --input-format song_rows or counts and provide column names."
    )


def assign_bins_from_years(df: pd.DataFrame, year_col: str, bins: list[BinSpec]) -> pd.Series:
    years = pd.to_numeric(df[year_col], errors="coerce")

    def label_for_year(value: float) -> str | None:
        if pd.isna(value):
            return None
        year = int(value)
        for spec in bins:
            if spec.start <= year < spec.end:
                return spec.label
        return None

    return years.map(label_for_year)


def normalize_genre(series: pd.Series) -> pd.Series:
    out = series.fillna("UNKNOWN").astype(str).str.strip().str.lower()
    out = out.mask(out == "", "UNKNOWN")
    return out


def build_counts(df: pd.DataFrame, args: argparse.Namespace, bins: list[BinSpec]) -> tuple[pd.DataFrame, dict]:
    input_format = infer_input_format(df, args.input_format)
    genre_col = args.genre_col or first_existing(df.columns, ["tag", "genre"], "genre column")

    if args.bin_col:
        bin_col = args.bin_col
        if bin_col not in df.columns:
            raise ValueError(f"Missing --bin-col '{bin_col}'. Available: {list(df.columns)}")
        working_bin = df[bin_col].astype(str)
        rows_before_bin_filter = len(df)
        rows_after_bin_filter = rows_before_bin_filter
    else:
        bin_candidates = ["bin_label", "decade", "time_bin", "bin"]
        bin_col = next((c for c in bin_candidates if c in df.columns), "")
        if bin_col:
            working_bin = df[bin_col].astype(str)
            rows_before_bin_filter = len(df)
            rows_after_bin_filter = rows_before_bin_filter
        else:
            year_col = args.year_col or first_existing(df.columns, ["year", "release_year"], "year column")
            working_bin = assign_bins_from_years(df, year_col, bins)
            rows_before_bin_filter = len(df)
            rows_after_bin_filter = int(working_bin.notna().sum())

    working = df.copy()
    working["__bin_label"] = working_bin
    working["__genre"] = normalize_genre(working[genre_col])
    working = working[working["__bin_label"].notna() & (working["__bin_label"].astype(str) != "")].copy()

    if input_format == "counts":
        songs_col = args.songs_col or first_existing(
            working.columns, ["songs_abs", "song_count", "n_songs", "songs"], "song-count column"
        )
        tokens_col = args.tokens_col or first_existing(
            working.columns, ["tokens_abs", "token_count", "n_tokens", "tokens_total"], "token-count column"
        )
        working[songs_col] = pd.to_numeric(working[songs_col], errors="coerce").fillna(0).astype("int64")
        working[tokens_col] = pd.to_numeric(working[tokens_col], errors="coerce").fillna(0).astype("int64")
        counts = (
            working.groupby(["__bin_label", "__genre"], as_index=False)
            .agg(songs_abs=(songs_col, "sum"), tokens_abs=(tokens_col, "sum"))
            .rename(columns={"__bin_label": "bin_label", "__genre": "genre"})
        )
    else:
        token_col = args.token_col or first_existing(
            working.columns, ["token_count", "n_tokens", "tokens", "tokens_abs"], "token-count column"
        )
        working[token_col] = pd.to_numeric(working[token_col], errors="coerce").fillna(0).astype("int64")
        working = working[working[token_col] > 0].copy()
        counts = (
            working.groupby(["__bin_label", "__genre"], as_index=False)
            .agg(songs_abs=(token_col, "size"), tokens_abs=(token_col, "sum"))
            .rename(columns={"__bin_label": "bin_label", "__genre": "genre"})
        )

    run_info = {
        "input_format": input_format,
        "input_rows": int(len(df)),
        "rows_before_bin_filter": int(rows_before_bin_filter),
        "rows_after_bin_filter": int(rows_after_bin_filter),
        "genre_col": genre_col,
        "bin_col_used": bin_col or "assigned_from_year",
        "count_rows": int(len(counts)),
        "no_retokenization": True,
    }
    return counts, run_info


def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    den = den.replace({0: pd.NA})
    return (num / den).fillna(0.0)


def add_relative_columns(counts: pd.DataFrame) -> pd.DataFrame:
    if counts.empty:
        raise ValueError("No count rows were produced. Check the input file and selected columns.")

    out = counts.copy()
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
    return out[ordered_cols].sort_values(
        ["bin_label", "tokens_abs", "songs_abs", "genre"],
        ascending=[True, False, False, True],
    )


def write_outputs(summary: pd.DataFrame, counts: pd.DataFrame, run_info: dict, args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts_csv = output_dir / "genre_by_bin_counts.csv"
    summary_csv = output_dir / "genre_by_bin_summary.csv"
    run_json = output_dir / "genre_by_bin_summary_run.json"
    xlsx_path = output_dir / "genre_by_bin_summary.xlsx"

    output_paths = [counts_csv, summary_csv, run_json] + ([xlsx_path] if args.write_xlsx else [])
    for path in output_paths:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")

    counts.to_csv(counts_csv, index=False)
    summary.to_csv(summary_csv, index=False)
    with run_json.open("w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, ensure_ascii=False)

    if args.write_xlsx:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            summary.to_excel(writer, index=False, sheet_name="summary_long")
            for value_col, sheet in [
                ("tokens_share_within_decade", "token_share_by_decade"),
                ("songs_share_within_decade", "song_share_by_decade"),
                ("tokens_share_within_genre_across_decades", "token_share_by_genre"),
                ("songs_share_within_genre_across_decades", "song_share_by_genre"),
                ("tokens_abs", "tokens_abs"),
                ("songs_abs", "songs_abs"),
            ]:
                pivot = summary.pivot(index="genre", columns="bin_label", values=value_col).fillna(0)
                pivot.to_excel(writer, sheet_name=sheet)

    print(f"Wrote counts:  {counts_csv}")
    print(f"Wrote summary: {summary_csv}")
    print(f"Wrote run log: {run_json}")
    if args.write_xlsx:
        print(f"Wrote Excel:   {xlsx_path}")


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    bins = parse_bin_edges(args.bin_edges)
    df = pd.read_csv(input_csv)
    counts, run_info = build_counts(df, args, bins)
    summary = add_relative_columns(counts)

    run_info.update(
        {
            "input_csv": str(input_csv),
            "output_dir": str(Path(args.output_dir)),
            "bin_edges": [spec.start for spec in bins] + [bins[-1].end],
            "bins": [spec.__dict__ for spec in bins],
            "songs_total": int(summary["songs_abs"].sum()),
            "tokens_total": int(summary["tokens_abs"].sum()),
            "genre_bin_rows": int(len(summary)),
        }
    )
    write_outputs(summary, counts, run_info, args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
