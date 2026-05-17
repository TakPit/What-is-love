#!/usr/bin/env python3
"""
Audit genre coverage for a pooled genre-balanced run.

This script is designed to retrieve as much planning information as possible in
one pass over the parquet shards. A single run writes both CSV and JSON outputs.

What it does
------------
1) Scans parquet lyric shards.
2) Detects likely year / lyrics / genre columns (or uses user-specified ones).
3) Builds a raw genre audit by time bin.
4) Optionally applies a raw -> collapsed genre mapping.
5) If a mapping is provided, computes strategy summaries for pooled
   genre-balanced runs, including:
   - intersection-min per-genre matching
   - equal-weight stress test
   - reference-mix feasibility (default reference = first retained bin)

Notes
-----
- Approximate token counts use a light regex tokenizer. They are intended for
  audit and planning, not as an exact replacement for the Phase 1 tokenizer.
- If --mapping-json is omitted, the script will look for a mapping file at a few
  conventional project paths so the SLURM launcher can stay minimal.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

LIKELY_YEAR_COLUMNS = [
    "year",
    "release_year",
    "song_year",
    "track_year",
    "original_year",
]
LIKELY_LYRICS_COLUMNS = [
    "lyrics",
    "lyric",
    "text",
    "content",
]
LIKELY_GENRE_COLUMNS = [
    "genre",
    "genres",
    "tag",
    "tags",
    "style",
    "styles",
    "artist_genres",
    "track_genre",
    "spotify_genres",
    "music_genre",
]
LIKELY_TITLE_COLUMNS = ["title", "song_title", "track_name", "name"]
LIKELY_ARTIST_COLUMNS = ["artist", "artist_name", "primary_artist", "singer"]
LIKELY_ID_COLUMNS = ["song_id", "id", "track_id", "uuid"]

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
MULTI_SEP_RE = re.compile(r"\s*(?:[,;|/]|\\)\s*")
SPACE_RE = re.compile(r"\s+")
DEFAULT_MAPPING_CANDIDATES = [
    Path("configs/phase1/genre_mapping_v1.json"),
    Path("configs/genre_mapping_v1.json"),
    Path("genre_mapping_v1.json"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit genre coverage for genre-balanced controls.")
    parser.add_argument(
        "--input-dir",
        default="data/genius-lyrics-cleaned",
        help="Directory containing parquet shards.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for audit outputs.")
    parser.add_argument(
        "--bin-edges",
        default="1970,1980,1990,2000,2010,2020",
        help="Comma-separated year edges. Default starts from the 1970s.",
    )
    parser.add_argument("--year-column", default=None)
    parser.add_argument("--lyrics-column", default=None)
    parser.add_argument("--genre-column", default=None)
    parser.add_argument("--title-column", default=None)
    parser.add_argument("--artist-column", default=None)
    parser.add_argument("--id-column", default=None)
    parser.add_argument(
        "--mapping-json",
        default=None,
        help=(
            "Optional JSON with {'map': {raw_genre: collapsed_genre, ...}, "
            "'priority_order': ['pop', 'rock', ...]}. If omitted, the script "
            "tries common project paths automatically. If a mapping is found, "
            "collapsed outputs and strategy summaries are written in the same run."
        ),
    )
    parser.add_argument("--top-k-raw", type=int, default=150, help="Top raw genres to summarize.")
    parser.add_argument("--min-songs-per-bin", type=int, default=1000)
    parser.add_argument("--min-approx-tokens-per-bin", type=int, default=500000)
    parser.add_argument(
        "--assignment-strategy",
        choices=["first_mapped", "priority_order"],
        default="priority_order",
        help="How to choose one collapsed genre when a song maps to multiple collapsed genres.",
    )
    parser.add_argument(
        "--reference-label",
        default=None,
        help="Reference label for the reference-mix feasibility summary. Default: first retained label.",
    )
    parser.add_argument(
        "--selected-collapsed-genres",
        default=None,
        help="Optional comma-separated subset of collapsed genres to focus strategy summaries on.",
    )
    return parser.parse_args()


def parse_bin_edges(text: str) -> List[int]:
    edges = [int(x.strip()) for x in text.split(",") if x.strip()]
    if len(edges) < 2:
        raise ValueError("Need at least two bin edges.")
    if edges != sorted(edges):
        raise ValueError("bin edges must be sorted ascending.")
    return edges


def make_bins(edges: Sequence[int]) -> List[Dict[str, Any]]:
    bins: List[Dict[str, Any]] = []
    for start, end in zip(edges[:-1], edges[1:]):
        bins.append({"start": start, "end_exclusive": end, "label": f"{start}_{end - 1}"})
    return bins


def detect_column(columns: Sequence[str], explicit: Optional[str], candidates: Sequence[str]) -> Optional[str]:
    if explicit:
        if explicit not in columns:
            raise ValueError(f"Requested column '{explicit}' not found. Available: {list(columns)}")
        return explicit
    lower_to_original = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_to_original:
            return lower_to_original[cand.lower()]
    for col in columns:
        col_lower = col.lower()
        for cand in candidates:
            if cand.lower() in col_lower:
                return col
    return None


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = text.replace("&", " and ")
    text = text.replace("_", " ")
    text = text.replace("-", " ")
    text = re.sub(r"[\[\]{}()\"']", " ", text)
    text = SPACE_RE.sub(" ", text).strip()
    return text


def dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def parse_genre_value(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        for item in value:
            out.extend(parse_genre_value(item))
        return dedupe_preserve_order(out)
    if isinstance(value, dict):
        out: List[str] = []
        for item in value.values():
            out.extend(parse_genre_value(item))
        return dedupe_preserve_order(out)

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []

    if (text.startswith("[") and text.endswith("]")) or (text.startswith("(") and text.endswith(")")):
        try:
            parsed = ast.literal_eval(text)
            return parse_genre_value(parsed)
        except Exception:
            pass

    parts = MULTI_SEP_RE.split(text)
    parts = [normalize_text(p) for p in parts]
    return dedupe_preserve_order([p for p in parts if p])


def approx_token_count(text: Any) -> int:
    if text is None:
        return 0
    if isinstance(text, float) and math.isnan(text):
        return 0
    tokens = TOKEN_RE.findall(str(text).lower())
    return len([t for t in tokens if len(t) > 1])


def year_to_label(year_value: Any, bins: Sequence[Dict[str, Any]]) -> Optional[str]:
    if year_value is None:
        return None
    try:
        year = int(float(year_value))
    except Exception:
        return None
    for bin_info in bins:
        if bin_info["start"] <= year < bin_info["end_exclusive"]:
            return bin_info["label"]
    return None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def choose_collapsed_label(
    raw_genres: Sequence[str],
    raw_to_collapsed: Dict[str, str],
    priority_order: Sequence[str],
    strategy: str,
) -> Tuple[Optional[str], List[str]]:
    mapped = [raw_to_collapsed[g] for g in raw_genres if g in raw_to_collapsed]
    mapped = dedupe_preserve_order(mapped)
    if not mapped:
        return None, []
    if len(mapped) == 1:
        return mapped[0], mapped
    if strategy == "first_mapped":
        return mapped[0], mapped
    if priority_order:
        priority_index = {genre: i for i, genre in enumerate(priority_order)}
        mapped_sorted = sorted(mapped, key=lambda x: priority_index.get(x, 10**9))
        return mapped_sorted[0], mapped
    return mapped[0], mapped


def safe_int_floor(value: float) -> int:
    if value <= 0:
        return 0
    return int(math.floor(value))


def make_pivot(
    count_map: Counter,
    ordered_labels: Sequence[str],
    value_name: str,
    genre_name: str,
) -> pd.DataFrame:
    rows = []
    genre_values = sorted({genre for (_, genre) in count_map.keys()})
    for genre in genre_values:
        row: Dict[str, Any] = {genre_name: genre}
        for label in ordered_labels:
            row[label] = int(count_map.get((label, genre), 0))
        rows.append(row)
    return pd.DataFrame(rows)


def build_presence_rows(
    count_map: Counter,
    token_map: Counter,
    ordered_labels: Sequence[str],
    genre_values: Sequence[str],
    min_songs_per_bin: int,
    min_approx_tokens_per_bin: int,
    genre_key_name: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for genre in genre_values:
        song_counts = [int(count_map.get((label, genre), 0)) for label in ordered_labels]
        token_counts = [int(token_map.get((label, genre), 0)) for label in ordered_labels]
        nonzero_bins = sum(1 for x in song_counts if x > 0)
        rows.append(
            {
                genre_key_name: genre,
                "bins_present_nonzero": int(nonzero_bins),
                "all_bins_present_nonzero": bool(nonzero_bins == len(ordered_labels)),
                "min_song_count_any_bin": int(min(song_counts) if song_counts else 0),
                "max_song_count_any_bin": int(max(song_counts) if song_counts else 0),
                "min_approx_tokens_any_bin": int(min(token_counts) if token_counts else 0),
                "max_approx_tokens_any_bin": int(max(token_counts) if token_counts else 0),
                "passes_song_threshold": bool(all(x >= min_songs_per_bin for x in song_counts)),
                "passes_token_threshold": bool(all(x >= min_approx_tokens_per_bin for x in token_counts)),
                "passes_both_thresholds": bool(
                    all(x >= min_songs_per_bin for x in song_counts)
                    and all(x >= min_approx_tokens_per_bin for x in token_counts)
                ),
            }
        )
    return rows


def strategy_long_rows(strategy: str, per_genre_counts: Dict[str, int], target_total: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for genre, count in per_genre_counts.items():
        rows.append(
            {
                "strategy": strategy,
                "collapsed_genre": genre,
                "target_song_count_per_bin": int(count),
                "target_song_share_within_bin": (count / target_total) if target_total else 0.0,
            }
        )
    return rows


def resolve_mapping_json(explicit_path: Optional[str]) -> Tuple[Optional[Path], str]:
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"mapping json not found: {path}")
        return path, "explicit"

    for candidate in DEFAULT_MAPPING_CANDIDATES:
        if candidate.exists():
            return candidate, "auto"
    return None, "none"


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    edges = parse_bin_edges(args.bin_edges)
    bins = make_bins(edges)
    ordered_labels = [bin_info["label"] for bin_info in bins]
    reference_label = args.reference_label or ordered_labels[0]
    if reference_label not in ordered_labels:
        raise ValueError(f"reference label '{reference_label}' not among retained labels: {ordered_labels}")

    parquet_files = sorted(input_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {input_dir}")

    schema_df = pd.read_parquet(parquet_files[0])
    columns = list(schema_df.columns)

    year_col = detect_column(columns, args.year_column, LIKELY_YEAR_COLUMNS)
    lyrics_col = detect_column(columns, args.lyrics_column, LIKELY_LYRICS_COLUMNS)
    genre_col = detect_column(columns, args.genre_column, LIKELY_GENRE_COLUMNS)
    title_col = detect_column(columns, args.title_column, LIKELY_TITLE_COLUMNS)
    artist_col = detect_column(columns, args.artist_column, LIKELY_ARTIST_COLUMNS)
    id_col = detect_column(columns, args.id_column, LIKELY_ID_COLUMNS)

    if year_col is None:
        raise ValueError(f"Could not detect year column from: {columns}")
    if lyrics_col is None:
        raise ValueError(f"Could not detect lyrics column from: {columns}")
    if genre_col is None:
        raise ValueError(
            "Could not detect genre column automatically. Pass --genre-column explicitly. "
            f"Available columns: {columns}"
        )

    requested_columns = [
        column
        for column in [year_col, lyrics_col, genre_col, title_col, artist_col, id_col]
        if column is not None
    ]

    mapping_path, mapping_source = resolve_mapping_json(args.mapping_json)
    mapping_payload: Dict[str, Any] = {}
    raw_to_collapsed: Dict[str, str] = {}
    priority_order: List[str] = []
    if mapping_path:
        mapping_payload = json.loads(mapping_path.read_text())
        raw_to_collapsed = {normalize_text(k): v for k, v in mapping_payload.get("map", {}).items()}
        priority_order = list(mapping_payload.get("priority_order", []))

    selected_collapsed_genres: Optional[List[str]] = None
    if args.selected_collapsed_genres:
        selected_collapsed_genres = [x.strip() for x in args.selected_collapsed_genres.split(",") if x.strip()]

    rows_seen = 0
    rows_in_bins = 0
    rows_with_any_genre = 0
    rows_missing_genre = 0

    bin_song_totals = Counter()
    bin_token_totals = Counter()

    raw_song_counts = Counter()
    raw_token_counts = Counter()
    raw_overall_counts = Counter()
    raw_examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    primary_raw_song_counts = Counter()
    primary_raw_token_counts = Counter()

    collapsed_song_counts = Counter()
    collapsed_token_counts = Counter()
    collapsed_ambiguous_songs = Counter()
    collapsed_unmapped_songs = Counter()

    for file_path in parquet_files:
        df = pd.read_parquet(file_path, columns=requested_columns)
        rows_seen += len(df)

        for row in df.itertuples(index=False):
            row_dict = row._asdict()
            label = year_to_label(row_dict.get(year_col), bins)
            if label is None:
                continue
            rows_in_bins += 1

            tok_count = approx_token_count(row_dict.get(lyrics_col))
            bin_song_totals[label] += 1
            bin_token_totals[label] += tok_count

            raw_genres = parse_genre_value(row_dict.get(genre_col))
            if not raw_genres:
                rows_missing_genre += 1
                continue
            rows_with_any_genre += 1

            title_val = row_dict.get(title_col) if title_col else None
            artist_val = row_dict.get(artist_col) if artist_col else None
            id_val = row_dict.get(id_col) if id_col else None

            for genre in raw_genres:
                raw_song_counts[(label, genre)] += 1
                raw_token_counts[(label, genre)] += tok_count
                raw_overall_counts[genre] += 1
                if len(raw_examples[genre]) < 5:
                    raw_examples[genre].append(
                        {
                            "song_id": id_val,
                            "title": title_val,
                            "artist": artist_val,
                            "label": label,
                        }
                    )

            primary = raw_genres[0]
            primary_raw_song_counts[(label, primary)] += 1
            primary_raw_token_counts[(label, primary)] += tok_count

            if raw_to_collapsed:
                chosen, mapped_set = choose_collapsed_label(
                    raw_genres=raw_genres,
                    raw_to_collapsed=raw_to_collapsed,
                    priority_order=priority_order,
                    strategy=args.assignment_strategy,
                )
                if chosen is None:
                    collapsed_unmapped_songs[label] += 1
                else:
                    if len(mapped_set) > 1:
                        collapsed_ambiguous_songs[label] += 1
                    collapsed_song_counts[(label, chosen)] += 1
                    collapsed_token_counts[(label, chosen)] += tok_count

    run_config = {
        "run_name": output_dir.name,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "bin_edges": edges,
        "bins": bins,
        "detected_columns": {
            "year": year_col,
            "lyrics": lyrics_col,
            "genre": genre_col,
            "title": title_col,
            "artist": artist_col,
            "id": id_col,
        },
        "mapping_json_requested": args.mapping_json,
        "mapping_json_resolved": str(mapping_path) if mapping_path else None,
        "mapping_json_resolution": mapping_source,
        "assignment_strategy": args.assignment_strategy,
        "min_songs_per_bin": args.min_songs_per_bin,
        "min_approx_tokens_per_bin": args.min_approx_tokens_per_bin,
        "reference_label": reference_label,
        "selected_collapsed_genres": selected_collapsed_genres,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))

    bin_total_rows = [
        {
            "label": label,
            "songs": int(bin_song_totals[label]),
            "approx_tokens": int(bin_token_totals[label]),
        }
        for label in ordered_labels
    ]
    write_csv(bin_total_rows, output_dir / "bin_totals.csv")

    raw_song_rows = [
        {"label": label, "raw_genre": genre, "song_count": int(count)}
        for (label, genre), count in raw_song_counts.items()
    ]
    raw_token_rows = [
        {"label": label, "raw_genre": genre, "approx_tokens": int(count)}
        for (label, genre), count in raw_token_counts.items()
    ]
    write_csv(raw_song_rows, output_dir / "raw_genre_song_counts_by_bin.csv")
    write_csv(raw_token_rows, output_dir / "raw_genre_token_counts_by_bin.csv")
    make_pivot(raw_song_counts, ordered_labels, "song_count", "raw_genre").to_csv(
        output_dir / "raw_genre_song_counts_pivot.csv", index=False
    )
    make_pivot(raw_token_counts, ordered_labels, "approx_tokens", "raw_genre").to_csv(
        output_dir / "raw_genre_token_counts_pivot.csv", index=False
    )

    primary_song_rows = [
        {"label": label, "primary_raw_genre": genre, "song_count": int(count)}
        for (label, genre), count in primary_raw_song_counts.items()
    ]
    primary_token_rows = [
        {"label": label, "primary_raw_genre": genre, "approx_tokens": int(count)}
        for (label, genre), count in primary_raw_token_counts.items()
    ]
    write_csv(primary_song_rows, output_dir / "primary_raw_genre_song_counts_by_bin.csv")
    write_csv(primary_token_rows, output_dir / "primary_raw_genre_token_counts_by_bin.csv")
    make_pivot(primary_raw_song_counts, ordered_labels, "song_count", "primary_raw_genre").to_csv(
        output_dir / "primary_raw_genre_song_counts_pivot.csv", index=False
    )
    make_pivot(primary_raw_token_counts, ordered_labels, "approx_tokens", "primary_raw_genre").to_csv(
        output_dir / "primary_raw_genre_token_counts_pivot.csv", index=False
    )

    top_raw = raw_overall_counts.most_common(args.top_k_raw)
    write_csv(
        [{"raw_genre": genre, "overall_exploded_song_count": int(count)} for genre, count in top_raw],
        output_dir / "top_raw_genres.csv",
    )

    example_rows: List[Dict[str, Any]] = []
    for genre, count in top_raw:
        for example in raw_examples.get(genre, []):
            example_rows.append(
                {
                    "raw_genre": genre,
                    "overall_exploded_song_count": int(count),
                    "label": example.get("label"),
                    "song_id": example.get("song_id"),
                    "title": example.get("title"),
                    "artist": example.get("artist"),
                }
            )
    write_csv(example_rows, output_dir / "raw_genre_examples.csv")

    raw_genres_sorted = [genre for genre, _ in top_raw]
    raw_presence_rows = build_presence_rows(
        count_map=raw_song_counts,
        token_map=raw_token_counts,
        ordered_labels=ordered_labels,
        genre_values=raw_genres_sorted,
        min_songs_per_bin=args.min_songs_per_bin,
        min_approx_tokens_per_bin=args.min_approx_tokens_per_bin,
        genre_key_name="raw_genre",
    )
    raw_presence_df = pd.DataFrame(raw_presence_rows)
    if not raw_presence_df.empty:
        raw_presence_df = raw_presence_df.sort_values(
            ["passes_both_thresholds", "min_song_count_any_bin", "min_approx_tokens_any_bin"],
            ascending=[False, False, False],
        )
    raw_presence_df.to_csv(output_dir / "raw_genre_presence_summary.csv", index=False)

    run_summary: Dict[str, Any] = {
        "rows_seen": rows_seen,
        "rows_in_requested_bins": rows_in_bins,
        "rows_with_any_genre": rows_with_any_genre,
        "rows_missing_genre": rows_missing_genre,
        "bin_totals": bin_total_rows,
        "genre_column_detected": genre_col,
        "mapping_json_resolved": str(mapping_path) if mapping_path else None,
        "mapping_json_resolution": mapping_source,
        "recommended_next_step": (
            "Inspect raw_genre_presence_summary.csv, raw_genre_examples.csv, and top_raw_genres.csv. "
            "If the mapping file was detected, also inspect balance_strategy_comparison.csv and "
            "balance_strategy_targets_long.csv to choose the pooled genre-balanced design."
            if mapping_path
            else "Inspect raw_genre_presence_summary.csv, raw_genre_examples.csv, and top_raw_genres.csv. "
            "Then add a collapsed genre mapping JSON and rerun once to get pooled genre-balance strategy summaries."
        ),
    }

    if raw_to_collapsed:
        collapsed_labels_all = sorted({genre for (_, genre) in collapsed_song_counts.keys()})

        collapsed_song_rows = [
            {"label": label, "collapsed_genre": genre, "song_count": int(count)}
            for (label, genre), count in collapsed_song_counts.items()
        ]
        collapsed_token_rows = [
            {"label": label, "collapsed_genre": genre, "approx_tokens": int(count)}
            for (label, genre), count in collapsed_token_counts.items()
        ]
        write_csv(collapsed_song_rows, output_dir / "collapsed_genre_song_counts_by_bin.csv")
        write_csv(collapsed_token_rows, output_dir / "collapsed_genre_token_counts_by_bin.csv")
        make_pivot(collapsed_song_counts, ordered_labels, "song_count", "collapsed_genre").to_csv(
            output_dir / "collapsed_genre_song_counts_pivot.csv", index=False
        )
        make_pivot(collapsed_token_counts, ordered_labels, "approx_tokens", "collapsed_genre").to_csv(
            output_dir / "collapsed_genre_token_counts_pivot.csv", index=False
        )

        collapsed_presence_rows = build_presence_rows(
            count_map=collapsed_song_counts,
            token_map=collapsed_token_counts,
            ordered_labels=ordered_labels,
            genre_values=collapsed_labels_all,
            min_songs_per_bin=args.min_songs_per_bin,
            min_approx_tokens_per_bin=args.min_approx_tokens_per_bin,
            genre_key_name="collapsed_genre",
        )
        collapsed_presence_df = pd.DataFrame(collapsed_presence_rows)
        if not collapsed_presence_df.empty:
            collapsed_presence_df = collapsed_presence_df.sort_values(
                ["passes_both_thresholds", "min_song_count_any_bin", "min_approx_tokens_any_bin"],
                ascending=[False, False, False],
            )
        collapsed_presence_df.to_csv(output_dir / "collapsed_genre_presence_summary.csv", index=False)

        collapsed_share_rows: List[Dict[str, Any]] = []
        for genre in collapsed_labels_all:
            for label in ordered_labels:
                songs = int(collapsed_song_counts.get((label, genre), 0))
                approx_tokens = int(collapsed_token_counts.get((label, genre), 0))
                total_songs = int(bin_song_totals[label]) or 0
                total_tokens = int(bin_token_totals[label]) or 0
                collapsed_share_rows.append(
                    {
                        "label": label,
                        "collapsed_genre": genre,
                        "song_count": songs,
                        "approx_tokens": approx_tokens,
                        "song_share_within_bin": (songs / total_songs) if total_songs else 0.0,
                        "approx_token_share_within_bin": (approx_tokens / total_tokens) if total_tokens else 0.0,
                    }
                )
        write_csv(collapsed_share_rows, output_dir / "collapsed_genre_shares_by_bin.csv")

        feasible_rows = [
            row for row in collapsed_presence_rows if row["passes_both_thresholds"]
        ]
        feasible_genres = [row["collapsed_genre"] for row in feasible_rows]
        if selected_collapsed_genres:
            feasible_genres = [genre for genre in selected_collapsed_genres if genre in feasible_genres]

        strategy_comparison_rows: List[Dict[str, Any]] = []
        strategy_long_targets: List[Dict[str, Any]] = []
        strategy_summary: Dict[str, Any] = {
            "reference_label": reference_label,
            "feasible_genres_meeting_both_thresholds": feasible_genres,
        }

        if feasible_genres:
            per_genre_min_counts = {
                genre: min(int(collapsed_song_counts.get((label, genre), 0)) for label in ordered_labels)
                for genre in feasible_genres
            }
            per_genre_min_tokens = {
                genre: min(int(collapsed_token_counts.get((label, genre), 0)) for label in ordered_labels)
                for genre in feasible_genres
            }

            intersection_total_songs = int(sum(per_genre_min_counts.values()))
            intersection_total_tokens = int(sum(per_genre_min_tokens.values()))
            strategy_comparison_rows.append(
                {
                    "strategy": "intersection_min",
                    "genres_used": ",".join(feasible_genres),
                    "n_genres": len(feasible_genres),
                    "target_total_songs_per_bin": intersection_total_songs,
                    "approx_total_tokens_per_bin_floor": intersection_total_tokens,
                    "notes": "Best default for the pooled genre-balanced run. Uses each genre's largest common count across bins.",
                }
            )
            strategy_long_targets.extend(
                strategy_long_rows("intersection_min", per_genre_min_counts, intersection_total_songs)
            )
            strategy_summary["intersection_min"] = {
                "target_total_songs_per_bin": intersection_total_songs,
                "approx_total_tokens_per_bin_floor": intersection_total_tokens,
                "per_genre_song_targets": per_genre_min_counts,
            }

            common_equal_weight_count = min(per_genre_min_counts.values())
            equal_weight_counts = {genre: common_equal_weight_count for genre in feasible_genres}
            equal_weight_total_songs = int(common_equal_weight_count * len(feasible_genres))
            strategy_comparison_rows.append(
                {
                    "strategy": "equal_weight",
                    "genres_used": ",".join(feasible_genres),
                    "n_genres": len(feasible_genres),
                    "target_total_songs_per_bin": equal_weight_total_songs,
                    "approx_total_tokens_per_bin_floor": pd.NA,
                    "notes": "Stronger stress test. Forces identical per-genre counts, usually wastes more data than intersection_min.",
                }
            )
            strategy_long_targets.extend(
                strategy_long_rows("equal_weight", equal_weight_counts, equal_weight_total_songs)
            )
            strategy_summary["equal_weight"] = {
                "target_total_songs_per_bin": equal_weight_total_songs,
                "per_genre_song_targets": equal_weight_counts,
            }

            reference_counts = {
                genre: int(collapsed_song_counts.get((reference_label, genre), 0))
                for genre in feasible_genres
            }
            reference_total = sum(reference_counts.values())
            if reference_total > 0:
                reference_props = {genre: count / reference_total for genre, count in reference_counts.items()}
                feasible_totals: List[int] = []
                for genre, prop in reference_props.items():
                    if prop <= 0:
                        continue
                    feasible_totals.append(safe_int_floor(per_genre_min_counts[genre] / prop))
                reference_total_feasible = min(feasible_totals) if feasible_totals else 0
                reference_targets = {
                    genre: safe_int_floor(reference_total_feasible * prop)
                    for genre, prop in reference_props.items()
                }
                realized_reference_total = int(sum(reference_targets.values()))
                strategy_comparison_rows.append(
                    {
                        "strategy": f"reference_mix_{reference_label}",
                        "genres_used": ",".join(feasible_genres),
                        "n_genres": len(feasible_genres),
                        "target_total_songs_per_bin": realized_reference_total,
                        "approx_total_tokens_per_bin_floor": pd.NA,
                        "notes": "Keeps the reference-bin genre proportions. More arbitrary than intersection_min.",
                    }
                )
                strategy_long_targets.extend(
                    strategy_long_rows(f"reference_mix_{reference_label}", reference_targets, realized_reference_total)
                )
                strategy_summary[f"reference_mix_{reference_label}"] = {
                    "target_total_songs_per_bin": realized_reference_total,
                    "reference_label": reference_label,
                    "reference_props": reference_props,
                    "per_genre_song_targets": reference_targets,
                }

            strategy_summary["recommended_main_strategy"] = "intersection_min"
        else:
            strategy_summary["recommended_main_strategy"] = None
            strategy_summary["warning"] = (
                "No collapsed genres passed both thresholds across all retained bins. "
                "Relax thresholds, collapse more aggressively, or shift the start decade later."
            )

        strategy_comparison_df = pd.DataFrame(strategy_comparison_rows)
        if strategy_comparison_df.empty:
            strategy_comparison_df = pd.DataFrame(
                columns=[
                    "strategy",
                    "genres_used",
                    "n_genres",
                    "target_total_songs_per_bin",
                    "approx_total_tokens_per_bin_floor",
                    "notes",
                ]
            )
        strategy_comparison_df.to_csv(output_dir / "balance_strategy_comparison.csv", index=False)
        write_csv(strategy_long_targets, output_dir / "balance_strategy_targets_long.csv")
        (output_dir / "balance_strategy_summary.json").write_text(json.dumps(strategy_summary, indent=2))

        run_summary["collapsed_mapping_summary"] = {
            "mapping_size": len(raw_to_collapsed),
            "priority_order": priority_order,
            "collapsed_genres_detected": collapsed_labels_all,
            "ambiguous_songs_by_bin": {label: int(collapsed_ambiguous_songs[label]) for label in ordered_labels},
            "unmapped_songs_by_bin": {label: int(collapsed_unmapped_songs[label]) for label in ordered_labels},
            "strategy_summary_file": "balance_strategy_summary.json",
        }

    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
