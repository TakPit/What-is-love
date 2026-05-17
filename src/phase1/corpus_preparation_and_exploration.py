#!/usr/bin/env python3
from __future__ import annotations

"""
Prepare, optionally rebalance, bin, and sanity-check lyric corpora in one pass.

This script merges the current phase-1 corpus preparation and light exploration
steps into a single entry point:
1) read raw Genius parquet shards,
2) apply the current conservative cleaning/tokenization,
3) assign each song to a user-defined time bin,
4) optionally rebalance overrepresented bins to a common token budget or fixed per-genre song quotas,
5) write one gzipped tokenized sentence file per bin,
6) save compact, training-oriented summaries and sanity reports.

The binning is defined by a list of increasing year edges, e.g.
  1960,1970,1980,1990,2000,2010,2020
which creates half-open bins:
  [1960,1970), [1970,1980), ... [2010,2020)
with output files named:
  1960_1969.txt.gz, 1970_1979.txt.gz, ... , 2010_2019.txt.gz
"""

import argparse
import csv
import gzip
import json
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import polars as pl

REQUIRED_COLUMNS = ["title", "artist", "tag", "year", "lyrics"]

HEADER_LINE_RE = re.compile(r"^\[[^\]]+\]\s*$")
INLINE_BRACKET_RE = re.compile(r"\[[^\]]+\]")
MULTISPACE_RE = re.compile(r"\s+")
QUOTE_BOUNDARY_RE = re.compile(r'"\s+"')
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
REPEATED_CHAR_RE = re.compile(r"(.)\1\1+")
APOSTROPHE_RE = re.compile(r"'")
ASCII_ALPHA_RE = re.compile(r"^[a-z]+(?:'[a-z]+)?$")

TRANSLATION_TABLE = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
})

DEFAULT_TARGETS = [
    "love", "heart", "baby", "kiss", "touch",
    "forever", "mine", "desire", "hurt", "broken",
]
DEFAULT_THRESHOLDS = [5, 10, 20, 50]
DEFAULT_EXACT_FILLERS = [
    "oh", "ooh", "oooh", "ooooh", "ah", "aah", "aaah", "uh", "uhh",
    "huh", "hm", "hmm", "mmm", "mm", "nah", "na", "la", "lalala",
    "woah", "whoa", "yeah", "yea", "yeh", "yo", "hey", "ayy", "aye",
    "ha", "hah", "hee", "ho",
]

FILLER_REMOVAL_TOKENS = {
    "ah", "aah", "aaah", "eh", "ha", "hey", "hm", "hmm", "hmmm", "huh",
    "la", "mm", "mmm", "na", "nah", "oh", "ooh", "uh", "uhh", "whoa",
    "woah", "ye", "yea", "yeah", "yo", "ahh", "ahhh", "haa", "haaah",
    "hah", "haha", "heh", "hmhm", "hmmh", "laa", "laaa", "naa", "naaa",
    "nahh", "ohh", "ohhh", "oohh", "oooh", "ooooh", "uhhh", "whoooa",
    "woooah", "yeahh", "yeahhh", "aye", "ayy",
}
ONE_CHAR_TOKEN_WHITELIST = {"i", "a"}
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

VALID_BALANCE_MODES = {"none", "equal_tokens", "genre_fixed_quotas"}
VALID_STRATIFY_MODES = {"none", "tag"}


class BinSpec(tuple):
    @property
    def start(self) -> int:
        return self[0]

    @property
    def end(self) -> int:
        return self[1]

    @property
    def label(self) -> str:
        return self[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare and sanity-check lyric corpora for arbitrary year bins in one pass."
        )
    )
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Directory containing parquet shards, or a single parquet file.")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Run directory under results/phase1/corpus_preparation_and_exploration/<run-id>")
    parser.add_argument("--bin-edges", type=str, required=True,
                        help="Comma-separated increasing year edges, e.g. 1960,1970,1980,1990,2000,2010,2020")
    parser.add_argument("--targets", type=str, default=",".join(DEFAULT_TARGETS),
                        help="Comma-separated target words to track by bin.")
    parser.add_argument("--thresholds", type=str, default=",".join(str(x) for x in DEFAULT_THRESHOLDS),
                        help="Comma-separated vocabulary thresholds, e.g. 5,10,20,50")
    parser.add_argument("--top-n", type=int, default=100,
                        help="How many top tokens to save per bin in top_tokens_by_bin.json")
    parser.add_argument("--sample-n", type=int, default=0,
                        help="If > 0, stop after this many valid songs inside the requested year range.")
    parser.add_argument("--dedup-adjacent-lines", action="store_true",
                        help="Remove adjacent identical cleaned lines within each song.")
    parser.add_argument("--balance-mode", type=str, default="none", choices=sorted(VALID_BALANCE_MODES),
                        help="Optional corpus balancing. 'equal_tokens' downsamples larger bins to the smallest bin token budget.")
    parser.add_argument("--balance-stratify-by", type=str, default="tag", choices=sorted(VALID_STRATIFY_MODES),
                        help="When balancing, preserve within-bin composition by this field. 'tag' uses the genre/tag column.")
    parser.add_argument("--balance-seed", type=int, default=42,
                        help="Random seed used for balanced downsampling.")
    parser.add_argument("--genre-keep", type=str, default="",
                        help="Comma-separated genre labels to retain before writing the corpus. Works with balance-mode=none for full-size within-genre runs, and with balance-mode=genre_fixed_quotas for quota-balanced pooled runs.")
    parser.add_argument("--genre-song-quotas", type=str, default="",
                        help="Comma-separated per-genre song quotas, e.g. pop:32786,rock:16869.")
    return parser.parse_args()


def discover_parquet_files(input_path: str) -> list[Path]:
    path = Path(input_path)
    if path.is_file():
        if path.suffix != ".parquet":
            raise ValueError(f"Expected a .parquet file, got: {path}")
        return [path]
    files = sorted(path.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under: {path}")
    return files


def parse_csv_list(text: str) -> list[str]:
    return [part.strip().lower() for part in text.split(",") if part.strip()]


def parse_thresholds(text: str) -> list[int]:
    vals = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(int(part))
    if not vals:
        raise ValueError("At least one threshold is required.")
    return sorted(set(vals))


def parse_genre_song_quotas(text: str) -> dict[str, int]:
    quotas: dict[str, int] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                "Each genre quota must have the form genre:int, e.g. pop:32786"
            )
        genre, quota_text = part.split(":", 1)
        genre = genre.strip().lower()
        quota = int(quota_text.strip())
        if not genre:
            raise ValueError("Genre quota keys must not be empty.")
        if quota <= 0:
            raise ValueError("Genre quotas must be positive integers.")
        quotas[genre] = quota
    return quotas


def parse_bin_edges(text: str) -> list[BinSpec]:
    edges = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        edges.append(int(part))
    if len(edges) < 2:
        raise ValueError("At least two bin edges are required.")
    if edges != sorted(edges) or len(set(edges)) != len(edges):
        raise ValueError("Bin edges must be strictly increasing.")

    bins: list[BinSpec] = []
    for start, end in zip(edges[:-1], edges[1:]):
        if end <= start:
            raise ValueError("Each bin edge must be greater than the previous one.")
        label = f"{start}_{end - 1}"
        bins.append(BinSpec((start, end, label)))
    return bins


def assign_bin(year: int, bins: list[BinSpec]) -> BinSpec | None:
    for spec in bins:
        if spec.start <= year < spec.end:
            return spec
    return None


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return text.translate(TRANSLATION_TABLE)


def normalize_tag(value: object) -> str:
    if value is None:
        return "unknown"
    tag = str(value).strip().lower()
    return tag if tag else "unknown"


def normalize_repeated_filler_token(token: str) -> tuple[str, bool]:
    for pattern, canonical in REPEATED_FILLER_PATTERNS:
        if pattern.fullmatch(token):
            return canonical, canonical != token
    return token, False


def filter_and_normalize_tokens(tokens: list[str]) -> tuple[list[str], int, int, int]:
    filtered: list[str] = []
    repeated_fillers_normalized = 0
    fillers_removed = 0
    one_char_tokens_dropped = 0

    for token in tokens:
        token, changed = normalize_repeated_filler_token(token)
        if changed:
            repeated_fillers_normalized += 1

        if token in FILLER_REMOVAL_TOKENS:
            fillers_removed += 1
            continue

        if len(token) == 1 and token not in ONE_CHAR_TOKEN_WHITELIST:
            one_char_tokens_dropped += 1
            continue

        filtered.append(token)

    return filtered, repeated_fillers_normalized, fillers_removed, one_char_tokens_dropped


def prepare_song(lyrics: str, dedup_adjacent_lines: bool) -> dict:
    text = normalize_text(lyrics)
    text = QUOTE_BOUNDARY_RE.sub("\n", text)
    text = text.replace('"', "")

    raw_nonempty_lines = [line.strip() for line in text.splitlines() if line.strip()]
    headers_removed = 0
    cleaned_lines = []
    for line in raw_nonempty_lines:
        if HEADER_LINE_RE.fullmatch(line):
            headers_removed += 1
            continue
        line = INLINE_BRACKET_RE.sub(" ", line)
        line = line.replace('"', "")
        line = MULTISPACE_RE.sub(" ", line).strip()
        if line:
            cleaned_lines.append(line)

    adjacent_dups_removed = 0
    if dedup_adjacent_lines:
        deduped_lines = []
        last_key = None
        for line in cleaned_lines:
            key = line.casefold()
            if key == last_key:
                adjacent_dups_removed += 1
                continue
            deduped_lines.append(line)
            last_key = key
    else:
        deduped_lines = cleaned_lines

    tokenized_lines = []
    token_count = 0
    repeated_fillers_normalized = 0
    fillers_removed = 0
    one_char_tokens_dropped = 0

    for line in deduped_lines:
        raw_tokens = TOKEN_RE.findall(line.lower())
        if not raw_tokens:
            continue
        tokens, n_norm, n_fillers, n_onechar = filter_and_normalize_tokens(raw_tokens)
        repeated_fillers_normalized += n_norm
        fillers_removed += n_fillers
        one_char_tokens_dropped += n_onechar
        if tokens:
            tokenized_lines.append(tokens)
            token_count += len(tokens)

    return {
        "raw_nonempty_lines": len(raw_nonempty_lines),
        "clean_lines": len(cleaned_lines),
        "final_lines": len(deduped_lines),
        "headers_removed": headers_removed,
        "adjacent_dups_removed": adjacent_dups_removed,
        "tokenized_lines": tokenized_lines,
        "token_line_count": len(tokenized_lines),
        "token_count": token_count,
        "repeated_fillers_normalized": repeated_fillers_normalized,
        "fillers_removed": fillers_removed,
        "one_char_tokens_dropped": one_char_tokens_dropped,
    }


def safe_year(value: object) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def open_bin_writer(base_dir: Path, label: str, cache: dict[str, gzip.GzipFile]) -> gzip.GzipFile:
    if label not in cache:
        cache[label] = gzip.open(base_dir / f"{label}.txt.gz", "wt", encoding="utf-8")
    return cache[label]


def percentile(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    if lower == upper:
        return float(values[lower])
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def rate_per_million(count: int, total: int) -> float:
    return round((count / total) * 1_000_000, 3) if total else 0.0


def compute_bin_sanity(token_counter: Counter[str], line_lengths: list[int], exact_fillers: set[str]) -> dict:
    token_total = int(sum(token_counter.values()))
    vocab_size = len(token_counter)
    hapax_count = sum(1 for _, c in token_counter.items() if c == 1)
    repeated_char_total = sum(c for tok, c in token_counter.items() if REPEATED_CHAR_RE.search(tok))
    apostrophe_total = sum(c for tok, c in token_counter.items() if APOSTROPHE_RE.search(tok))
    malformed_total = sum(c for tok, c in token_counter.items() if ASCII_ALPHA_RE.fullmatch(tok) is None)
    exact_filler_left_total = sum(c for tok, c in token_counter.items() if tok in exact_fillers)
    return {
        "token_total": token_total,
        "vocab_size": vocab_size,
        "hapax_count": hapax_count,
        "hapax_share": round(hapax_count / vocab_size, 4) if vocab_size else 0.0,
        "ttr_per_1k": round(vocab_size / token_total * 1000.0, 4) if token_total else 0.0,
        "line_count": len(line_lengths),
        "median_line_len": statistics.median(line_lengths) if line_lengths else 0,
        "p90_line_len": round(percentile(line_lengths, 0.90), 2),
        "p99_line_len": round(percentile(line_lengths, 0.99), 2),
        "max_line_len": max(line_lengths) if line_lengths else 0,
        "repeated_char_total": repeated_char_total,
        "apostrophe_total": apostrophe_total,
        "malformed_total": malformed_total,
        "exact_filler_left_total": exact_filler_left_total,
    }


def write_csv(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def iter_valid_rows(input_files: list[Path], bins: list[BinSpec], sample_n: int) -> Iterable[tuple[int, dict, BinSpec]]:
    valid_in_range_rows = 0
    global_idx = 0

    for parquet_file in input_files:
        df = pl.read_parquet(parquet_file, columns=REQUIRED_COLUMNS, use_pyarrow=True)
        for row in df.iter_rows(named=True):
            title = row.get("title")
            artist = row.get("artist")
            tag = row.get("tag")
            year = safe_year(row.get("year"))
            lyrics = row.get("lyrics")

            if title is None or artist is None or tag is None or lyrics is None:
                global_idx += 1
                continue
            lyrics = str(lyrics)
            if not lyrics.strip():
                global_idx += 1
                continue
            if year is None:
                global_idx += 1
                continue

            spec = assign_bin(year, bins)
            if spec is None:
                global_idx += 1
                continue

            valid_in_range_rows += 1
            yield global_idx, row, spec
            global_idx += 1

            if sample_n > 0 and valid_in_range_rows >= sample_n:
                return
        if sample_n > 0 and valid_in_range_rows >= sample_n:
            return


def collect_song_manifest(
    input_files: list[Path],
    bins: list[BinSpec],
    dedup_adjacent_lines: bool,
    sample_n: int,
) -> tuple[list[dict], dict]:
    manifest: list[dict] = []
    manifest_summary = {
        "rows_in_requested_bins": 0,
        "rows_kept_for_training": 0,
        "global_repeated_fillers_normalized": 0,
        "global_filler_tokens_removed": 0,
        "global_one_char_tokens_dropped": 0,
    }

    for global_idx, row, spec in iter_valid_rows(input_files, bins, sample_n):
        manifest_summary["rows_in_requested_bins"] += 1
        prepared = prepare_song(lyrics=str(row["lyrics"]), dedup_adjacent_lines=dedup_adjacent_lines)
        manifest_summary["global_repeated_fillers_normalized"] += prepared["repeated_fillers_normalized"]
        manifest_summary["global_filler_tokens_removed"] += prepared["fillers_removed"]
        manifest_summary["global_one_char_tokens_dropped"] += prepared["one_char_tokens_dropped"]

        if prepared["token_line_count"] == 0:
            continue

        manifest_summary["rows_kept_for_training"] += 1
        manifest.append({
            "global_idx": global_idx,
            "bin_label": spec.label,
            "tag": normalize_tag(row.get("tag")),
            "tokens": prepared["token_count"],
        })

    return manifest, manifest_summary


def allocate_integer_quotas(total_budget: int, weights: dict[str, int]) -> dict[str, int]:
    if total_budget <= 0 or not weights:
        return {key: 0 for key in weights}

    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        return {key: 0 for key in weights}

    base = {}
    remainders = []
    allocated = 0
    for key, weight in weights.items():
        exact = total_budget * (weight / weight_sum)
        floor_val = int(exact)
        base[key] = floor_val
        allocated += floor_val
        remainders.append((exact - floor_val, key))

    leftover = total_budget - allocated
    for _, key in sorted(remainders, reverse=True):
        if leftover <= 0:
            break
        base[key] += 1
        leftover -= 1

    return base


def choose_subset_close_to_quota(records: list[dict], quota_tokens: int, rng: random.Random) -> tuple[list[dict], list[dict], int]:
    if quota_tokens <= 0 or not records:
        return [], list(records), 0

    shuffled = list(records)
    rng.shuffle(shuffled)

    selected: list[dict] = []
    remaining: list[dict] = []
    selected_tokens = 0

    for rec in shuffled:
        next_total = selected_tokens + rec["tokens"]
        if abs(quota_tokens - next_total) <= abs(quota_tokens - selected_tokens):
            selected.append(rec)
            selected_tokens = next_total
        else:
            remaining.append(rec)

    return selected, remaining, selected_tokens


def improve_selection_to_target(
    selected: list[dict],
    remaining: list[dict],
    target_tokens: int,
) -> tuple[list[dict], list[dict], int]:
    current_tokens = sum(rec["tokens"] for rec in selected)

    while True:
        current_gap = abs(target_tokens - current_tokens)
        best_action = None
        best_idx = None
        best_new_gap = current_gap

        if current_tokens < target_tokens:
            for idx, rec in enumerate(remaining):
                new_gap = abs(target_tokens - (current_tokens + rec["tokens"]))
                if new_gap < best_new_gap:
                    best_action = "add"
                    best_idx = idx
                    best_new_gap = new_gap
        elif current_tokens > target_tokens:
            for idx, rec in enumerate(selected):
                new_gap = abs(target_tokens - (current_tokens - rec["tokens"]))
                if new_gap < best_new_gap:
                    best_action = "remove"
                    best_idx = idx
                    best_new_gap = new_gap

        if best_action is None or best_idx is None:
            break

        if best_action == "add":
            rec = remaining.pop(best_idx)
            selected.append(rec)
            current_tokens += rec["tokens"]
        else:
            rec = selected.pop(best_idx)
            remaining.append(rec)
            current_tokens -= rec["tokens"]

    return selected, remaining, current_tokens


def select_equal_token_song_ids(
    manifest: list[dict],
    bin_order: list[str],
    stratify_by: str,
    seed: int,
) -> tuple[set[int], dict, list[dict], list[dict]]:
    if not manifest:
        return set(), {}, [], []

    totals_by_bin: dict[str, int] = {label: 0 for label in bin_order}
    songs_by_bin: dict[str, int] = {label: 0 for label in bin_order}
    groups_by_bin: dict[str, dict[str, list[dict]]] = {
        label: defaultdict(list) for label in bin_order
    }

    for rec in manifest:
        label = rec["bin_label"]
        group_key = rec["tag"] if stratify_by == "tag" else "all"
        totals_by_bin[label] += rec["tokens"]
        songs_by_bin[label] += 1
        groups_by_bin[label][group_key].append(rec)

    nonempty_totals = {label: total for label, total in totals_by_bin.items() if total > 0}
    if not nonempty_totals:
        return set(), {}, [], []

    target_bin, target_tokens = min(nonempty_totals.items(), key=lambda item: item[1])
    rng = random.Random(seed)

    selected_ids: set[int] = set()
    balance_by_bin_rows: list[dict] = []
    balance_by_genre_rows: list[dict] = []

    for label in bin_order:
        total_tokens = totals_by_bin[label]
        if total_tokens == 0:
            balance_by_bin_rows.append({
                "bin_label": label,
                "original_songs": 0,
                "original_tokens": 0,
                "target_tokens": target_tokens,
                "selected_songs": 0,
                "selected_tokens": 0,
                "selected_over_target_ratio": None,
                "selection_mode": "empty_bin",
            })
            continue

        groups = groups_by_bin[label]
        group_token_totals = {group: sum(rec["tokens"] for rec in recs) for group, recs in groups.items()}
        group_song_totals = {group: len(recs) for group, recs in groups.items()}
        group_token_quotas = allocate_integer_quotas(target_tokens, group_token_totals)

        selected_by_group: dict[str, list[dict]] = {}
        remaining_by_group: dict[str, list[dict]] = {}
        selected_tokens_by_group: dict[str, int] = {}

        for group, recs in groups.items():
            quota_tokens = group_token_quotas.get(group, 0)
            chosen, leftover, chosen_tokens = choose_subset_close_to_quota(recs, quota_tokens, rng)
            selected_by_group[group] = chosen
            remaining_by_group[group] = leftover
            selected_tokens_by_group[group] = chosen_tokens

        selected_records = [rec for recs in selected_by_group.values() for rec in recs]
        remaining_records = [rec for recs in remaining_by_group.values() for rec in recs]
        selected_records, remaining_records, selected_tokens = improve_selection_to_target(
            selected=selected_records,
            remaining=remaining_records,
            target_tokens=target_tokens,
        )

        for rec in selected_records:
            selected_ids.add(rec["global_idx"])

        selected_songs = len(selected_records)
        balance_by_bin_rows.append({
            "bin_label": label,
            "original_songs": songs_by_bin[label],
            "original_tokens": total_tokens,
            "target_tokens": target_tokens,
            "selected_songs": selected_songs,
            "selected_tokens": selected_tokens,
            "selected_over_target_ratio": round(selected_tokens / target_tokens, 6) if target_tokens else None,
            "selection_mode": "all_kept" if label == target_bin and total_tokens == target_tokens else "equal_tokens",
        })

        selected_group_tokens = Counter(rec["tag"] if stratify_by == "tag" else "all" for rec in selected_records)
        if stratify_by == "tag":
            selected_group_token_totals = defaultdict(int)
            selected_group_song_totals = defaultdict(int)
            for rec in selected_records:
                selected_group_token_totals[rec["tag"]] += rec["tokens"]
                selected_group_song_totals[rec["tag"]] += 1
        else:
            selected_group_token_totals = {"all": selected_tokens}
            selected_group_song_totals = {"all": selected_songs}

        for group in sorted(groups):
            original_group_tokens = group_token_totals[group]
            original_group_songs = group_song_totals[group]
            kept_group_tokens = int(selected_group_token_totals.get(group, 0))
            kept_group_songs = int(selected_group_song_totals.get(group, 0))
            balance_by_genre_rows.append({
                "bin_label": label,
                "group": group,
                "original_songs": original_group_songs,
                "original_tokens": original_group_tokens,
                "original_token_share": round(original_group_tokens / total_tokens, 6) if total_tokens else None,
                "target_group_tokens": group_token_quotas.get(group, 0),
                "selected_songs": kept_group_songs,
                "selected_tokens": kept_group_tokens,
                "selected_token_share": round(kept_group_tokens / selected_tokens, 6) if selected_tokens else None,
            })

    balance_summary = {
        "balance_mode": "equal_tokens",
        "stratify_by": stratify_by,
        "seed": seed,
        "target_tokens": target_tokens,
        "reference_bin": target_bin,
        "original_tokens_by_bin": totals_by_bin,
        "original_songs_by_bin": songs_by_bin,
        "selected_song_count": len(selected_ids),
    }
    return selected_ids, balance_summary, balance_by_bin_rows, balance_by_genre_rows




def select_genre_fixed_quota_song_ids(
    manifest: list[dict],
    bin_order: list[str],
    keep_genres: list[str],
    genre_song_quotas: dict[str, int],
    seed: int,
) -> tuple[set[int], dict, list[dict], list[dict]]:
    if not manifest:
        return set(), {}, [], []

    keep_set = set(keep_genres)
    if set(genre_song_quotas) != keep_set:
        raise ValueError(
            "genre-keep and genre-song-quotas must refer to the same genre set."
        )

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    original_counts_by_bin: dict[str, int] = {label: 0 for label in bin_order}
    original_tokens_by_bin: dict[str, int] = {label: 0 for label in bin_order}

    for rec in manifest:
        label = rec["bin_label"]
        genre = rec["tag"]
        original_counts_by_bin[label] += 1
        original_tokens_by_bin[label] += rec["tokens"]
        if genre in keep_set:
            groups[(label, genre)].append(rec)

    rng = random.Random(seed)
    selected_ids: set[int] = set()
    balance_by_bin_rows: list[dict] = []
    balance_by_genre_rows: list[dict] = []

    for label in bin_order:
        selected_songs_this_bin = 0
        selected_tokens_this_bin = 0

        for genre in keep_genres:
            group_records = list(groups.get((label, genre), []))
            target_songs = genre_song_quotas[genre]
            available_songs = len(group_records)
            available_tokens = sum(rec["tokens"] for rec in group_records)

            if available_songs < target_songs:
                raise ValueError(
                    f"Not enough songs for bin={label}, genre={genre}: "
                    f"need {target_songs}, found {available_songs}."
                )

            rng.shuffle(group_records)
            chosen = group_records[:target_songs]
            chosen_tokens = sum(rec["tokens"] for rec in chosen)

            for rec in chosen:
                selected_ids.add(rec["global_idx"])

            selected_songs_this_bin += len(chosen)
            selected_tokens_this_bin += chosen_tokens

            balance_by_genre_rows.append({
                "bin_label": label,
                "group": genre,
                "original_songs": available_songs,
                "original_tokens": available_tokens,
                "original_token_share": round(available_tokens / original_tokens_by_bin[label], 6) if original_tokens_by_bin[label] else None,
                "target_group_tokens": None,
                "target_group_songs": target_songs,
                "selected_songs": len(chosen),
                "selected_tokens": chosen_tokens,
                "selected_token_share": None,
            })

        for row in balance_by_genre_rows[-len(keep_genres):]:
            row["selected_token_share"] = round(row["selected_tokens"] / selected_tokens_this_bin, 6) if selected_tokens_this_bin else None

        balance_by_bin_rows.append({
            "bin_label": label,
            "original_songs": original_counts_by_bin[label],
            "original_tokens": original_tokens_by_bin[label],
            "target_tokens": None,
            "selected_songs": selected_songs_this_bin,
            "selected_tokens": selected_tokens_this_bin,
            "selected_over_target_ratio": None,
            "selection_mode": "genre_fixed_quotas",
        })

    balance_summary = {
        "balance_mode": "genre_fixed_quotas",
        "seed": seed,
        "keep_genres": keep_genres,
        "genre_song_quotas": genre_song_quotas,
        "original_tokens_by_bin": original_tokens_by_bin,
        "original_songs_by_bin": original_counts_by_bin,
        "selected_song_count": len(selected_ids),
    }
    return selected_ids, balance_summary, balance_by_bin_rows, balance_by_genre_rows


def summarize_scan_only(input_files: list[Path], bins: list[BinSpec], sample_n: int) -> dict:
    summary = {
        "input_files_seen": len(input_files),
        "rows_seen": 0,
        "rows_missing_required": 0,
        "rows_invalid_year": 0,
        "rows_empty_lyrics": 0,
        "rows_outside_requested_bins": 0,
        "rows_in_requested_bins": 0,
        "rows_kept_for_training": 0,
        "global_repeated_fillers_normalized": 0,
        "global_filler_tokens_removed": 0,
        "global_one_char_tokens_dropped": 0,
    }

    valid_in_range_rows = 0
    stop_early = False
    for parquet_file in input_files:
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
            lyrics = str(lyrics)
            if not lyrics.strip():
                summary["rows_empty_lyrics"] += 1
                continue
            if year is None:
                summary["rows_invalid_year"] += 1
                continue

            spec = assign_bin(year, bins)
            if spec is None:
                summary["rows_outside_requested_bins"] += 1
                continue

            summary["rows_in_requested_bins"] += 1
            valid_in_range_rows += 1
            summary["rows_kept_for_training"] += 1
            if sample_n > 0 and valid_in_range_rows >= sample_n:
                stop_early = True
                break
        if stop_early:
            break

    return summary


def write_selected_corpus(
    input_files: list[Path],
    bins: list[BinSpec],
    output_dir: Path,
    selected_ids: set[int] | None,
    dedup_adjacent_lines: bool,
    sample_n: int,
    genre_keep: list[str] | None = None,
) -> tuple[list[dict], dict[str, Counter[str]], dict[str, list[int]], dict]:
    sentences_dir = output_dir / "sentences_by_bin"
    sentences_dir.mkdir(parents=True, exist_ok=True)
    keep_genres = {str(g).strip().lower() for g in (genre_keep or []) if str(g).strip()}

    writers: dict[str, gzip.GzipFile] = {}
    bin_preparation = {
        spec.label: {
            "bin_start": spec.start,
            "bin_end_exclusive": spec.end,
            "songs": 0,
            "raw_nonempty_lines": 0,
            "tokenized_lines": 0,
            "tokens": 0,
            "headers_removed": 0,
            "adjacent_dups_removed": 0,
            "repeated_fillers_normalized": 0,
            "fillers_removed": 0,
            "one_char_tokens_dropped": 0,
        }
        for spec in bins
    }
    token_counts_by_bin: dict[str, Counter[str]] = {spec.label: Counter() for spec in bins}
    line_lengths_by_bin: dict[str, list[int]] = {spec.label: [] for spec in bins}

    summary = {
        "rows_in_requested_bins": 0,
        "rows_after_genre_filter": 0,
        "rows_filtered_out_by_genre": 0,
        "rows_kept_for_training": 0,
        "genre_filter": sorted(keep_genres),
        "global_repeated_fillers_normalized": 0,
        "global_filler_tokens_removed": 0,
        "global_one_char_tokens_dropped": 0,
    }

    for global_idx, row, spec in iter_valid_rows(input_files, bins, sample_n):
        summary["rows_in_requested_bins"] += 1

        if keep_genres:
            row_genre = str(row.get("tag", "")).strip().lower()
            if row_genre not in keep_genres:
                summary["rows_filtered_out_by_genre"] += 1
                continue

        summary["rows_after_genre_filter"] += 1

        if selected_ids is not None and global_idx not in selected_ids:
            continue

        prepared = prepare_song(lyrics=str(row["lyrics"]), dedup_adjacent_lines=dedup_adjacent_lines)
        summary["global_repeated_fillers_normalized"] += prepared["repeated_fillers_normalized"]
        summary["global_filler_tokens_removed"] += prepared["fillers_removed"]
        summary["global_one_char_tokens_dropped"] += prepared["one_char_tokens_dropped"]

        if prepared["token_line_count"] == 0:
            continue

        summary["rows_kept_for_training"] += 1
        prep = bin_preparation[spec.label]
        prep["songs"] += 1
        prep["raw_nonempty_lines"] += prepared["raw_nonempty_lines"]
        prep["tokenized_lines"] += prepared["token_line_count"]
        prep["tokens"] += prepared["token_count"]
        prep["headers_removed"] += prepared["headers_removed"]
        prep["adjacent_dups_removed"] += prepared["adjacent_dups_removed"]
        prep["repeated_fillers_normalized"] += prepared["repeated_fillers_normalized"]
        prep["fillers_removed"] += prepared["fillers_removed"]
        prep["one_char_tokens_dropped"] += prepared["one_char_tokens_dropped"]

        writer = open_bin_writer(sentences_dir, spec.label, writers)
        for tokens in prepared["tokenized_lines"]:
            writer.write(" ".join(tokens) + "\n")
            token_counts_by_bin[spec.label].update(tokens)
            line_lengths_by_bin[spec.label].append(len(tokens))

    for fh in writers.values():
        fh.close()

    bin_summary_rows = []
    exact_fillers = set(DEFAULT_EXACT_FILLERS)
    for spec in bins:
        label = spec.label
        token_counter = token_counts_by_bin[label]
        line_lengths = line_lengths_by_bin[label]
        sanity = compute_bin_sanity(token_counter, line_lengths, exact_fillers)
        prep = bin_preparation[label]
        bin_summary_rows.append({
            "bin_label": label,
            "start_year": spec.start,
            "end_year": spec.end - 1,
            **prep,
            **sanity,
            "repeated_char_per_million": rate_per_million(sanity["repeated_char_total"], sanity["token_total"]),
            "apostrophe_per_million": rate_per_million(sanity["apostrophe_total"], sanity["token_total"]),
            "malformed_per_million": rate_per_million(sanity["malformed_total"], sanity["token_total"]),
        })

    return bin_summary_rows, token_counts_by_bin, line_lengths_by_bin, summary


def main() -> None:
    args = parse_args()
    input_files = discover_parquet_files(args.input_dir)
    bins = parse_bin_edges(args.bin_edges)
    targets = parse_csv_list(args.targets)
    thresholds = parse_thresholds(args.thresholds)
    genre_keep = parse_csv_list(args.genre_keep) if args.genre_keep else []
    genre_song_quotas = parse_genre_song_quotas(args.genre_song_quotas) if args.genre_song_quotas else {}

    if args.balance_mode == "genre_fixed_quotas":
        if not genre_keep:
            raise ValueError("--genre-keep is required when --balance-mode=genre_fixed_quotas")
        if not genre_song_quotas:
            raise ValueError("--genre-song-quotas is required when --balance-mode=genre_fixed_quotas")
        if set(genre_keep) != set(genre_song_quotas):
            raise ValueError("--genre-keep and --genre-song-quotas must refer to the same genres")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_scan_summary = summarize_scan_only(input_files, bins, args.sample_n)

    selected_ids: set[int] | None = None
    balance_summary: dict | None = None
    balance_by_bin_rows: list[dict] = []
    balance_by_genre_rows: list[dict] = []

    if args.balance_mode in {"equal_tokens", "genre_fixed_quotas"}:
        manifest, manifest_summary = collect_song_manifest(
            input_files=input_files,
            bins=bins,
            dedup_adjacent_lines=args.dedup_adjacent_lines,
            sample_n=args.sample_n,
        )
        if args.balance_mode == "equal_tokens":
            selected_ids, balance_summary, balance_by_bin_rows, balance_by_genre_rows = select_equal_token_song_ids(
                manifest=manifest,
                bin_order=[spec.label for spec in bins],
                stratify_by=args.balance_stratify_by,
                seed=args.balance_seed,
            )
        else:
            selected_ids, balance_summary, balance_by_bin_rows, balance_by_genre_rows = select_genre_fixed_quota_song_ids(
                manifest=manifest,
                bin_order=[spec.label for spec in bins],
                keep_genres=genre_keep,
                genre_song_quotas=genre_song_quotas,
                seed=args.balance_seed,
            )
        with open(output_dir / "balance_summary.json", "w", encoding="utf-8") as fh:
            json.dump(balance_summary, fh, indent=2, ensure_ascii=False)
        write_csv(
            output_dir / "balance_by_bin.csv",
            balance_by_bin_rows,
            [
                "bin_label", "original_songs", "original_tokens", "target_tokens",
                "selected_songs", "selected_tokens", "selected_over_target_ratio",
                "selection_mode",
            ],
        )
        write_csv(
            output_dir / "balance_by_genre.csv",
            balance_by_genre_rows,
            [
                "bin_label", "group", "original_songs", "original_tokens",
                "original_token_share", "target_group_tokens", "target_group_songs", "selected_songs",
                "selected_tokens", "selected_token_share",
            ],
        )
    else:
        manifest_summary = None

    bin_summary_rows, token_counts_by_bin, _, selected_summary = write_selected_corpus(
        input_files=input_files,
        bins=bins,
        output_dir=output_dir,
        selected_ids=selected_ids,
        dedup_adjacent_lines=args.dedup_adjacent_lines,
        sample_n=args.sample_n,
        genre_keep=genre_keep,
    )

    bin_order = [spec.label for spec in bins]

    run_config = {
        "input_dir": str(args.input_dir),
        "output_dir": str(output_dir),
        "bin_edges": [spec.start for spec in bins] + [bins[-1].end],
        "bins": [
            {"label": spec.label, "start": spec.start, "end_exclusive": spec.end, "end_inclusive": spec.end - 1}
            for spec in bins
        ],
        "targets": targets,
        "thresholds": thresholds,
        "dedup_adjacent_lines": bool(args.dedup_adjacent_lines),
        "sample_n": args.sample_n,
        "balance_mode": args.balance_mode,
        "balance_stratify_by": args.balance_stratify_by,
        "balance_seed": args.balance_seed,
        "genre_keep": genre_keep,
        "genre_filter_active": bool(genre_keep),
        "genre_filter_note": "genre_keep is applied before corpus writing for all balance modes; with balance_mode=none this gives full-size within-genre corpora.",
        "genre_song_quotas": genre_song_quotas,
    }
    if balance_summary is not None:
        run_config["balance_reference_bin"] = balance_summary.get("reference_bin")
        run_config["balance_target_tokens"] = balance_summary.get("target_tokens")

    with open(output_dir / "run_config.json", "w", encoding="utf-8") as fh:
        json.dump(run_config, fh, indent=2, ensure_ascii=False)

    target_rows = []
    threshold_rows = []
    top_tokens_payload: dict[str, list[list[object]]] = {}
    threshold_sets: dict[int, dict[str, set[str]]] = {thr: {} for thr in thresholds}

    for spec, row in zip(bins, bin_summary_rows):
        label = spec.label
        token_counter = token_counts_by_bin[label]
        sanity_token_total = row["token_total"]

        for target in targets:
            count = int(token_counter.get(target, 0))
            target_rows.append({
                "bin_label": label,
                "start_year": spec.start,
                "end_year": spec.end - 1,
                "target": target,
                "count": count,
                "per_million_tokens": rate_per_million(count, sanity_token_total),
            })

        for thr in thresholds:
            vocab_at_or_above = {tok for tok, count in token_counter.items() if count >= thr}
            threshold_sets[thr][label] = vocab_at_or_above
            threshold_rows.append({
                "bin_label": label,
                "start_year": spec.start,
                "end_year": spec.end - 1,
                "threshold": thr,
                "vocab_at_or_above_threshold": len(vocab_at_or_above),
            })

        top_tokens_payload[label] = [[tok, int(cnt)] for tok, cnt in token_counter.most_common(args.top_n)]

    shared_rows = []
    for thr in thresholds:
        sets = [threshold_sets[thr][label] for label in bin_order]
        intersection = set.intersection(*sets) if sets else set()
        shared_rows.append({
            "threshold": thr,
            "bins_considered": len(sets),
            "shared_vocab_all_bins": len(intersection),
        })

    write_csv(
        output_dir / "bin_summary.csv",
        bin_summary_rows,
        [
            "bin_label", "start_year", "end_year", "bin_start", "bin_end_exclusive",
            "songs", "raw_nonempty_lines", "tokenized_lines", "tokens", "headers_removed",
            "adjacent_dups_removed", "repeated_fillers_normalized", "fillers_removed",
            "one_char_tokens_dropped", "token_total", "vocab_size", "hapax_count",
            "hapax_share", "ttr_per_1k", "line_count", "median_line_len", "p90_line_len",
            "p99_line_len", "max_line_len", "repeated_char_total", "apostrophe_total",
            "malformed_total", "exact_filler_left_total", "repeated_char_per_million",
            "apostrophe_per_million", "malformed_per_million",
        ],
    )
    write_csv(
        output_dir / "target_word_counts_by_bin.csv",
        target_rows,
        ["bin_label", "start_year", "end_year", "target", "count", "per_million_tokens"],
    )
    write_csv(
        output_dir / "threshold_coverage_by_bin.csv",
        threshold_rows,
        ["bin_label", "start_year", "end_year", "threshold", "vocab_at_or_above_threshold"],
    )
    write_csv(
        output_dir / "shared_vocab_intersection.csv",
        shared_rows,
        ["threshold", "bins_considered", "shared_vocab_all_bins"],
    )
    with open(output_dir / "top_tokens_by_bin.json", "w", encoding="utf-8") as fh:
        json.dump(top_tokens_payload, fh, indent=2, ensure_ascii=False)

    preparation_summary = {
        **input_scan_summary,
        **selected_summary,
    }
    if manifest_summary is not None:
        preparation_summary["balance_manifest_rows_kept_for_training"] = manifest_summary["rows_kept_for_training"]
        preparation_summary["balance_manifest_rows_in_requested_bins"] = manifest_summary["rows_in_requested_bins"]
    with open(output_dir / "preparation_summary.json", "w", encoding="utf-8") as fh:
        json.dump(preparation_summary, fh, indent=2, ensure_ascii=False)

    tokens_by_label = {row["bin_label"]: row["token_total"] for row in bin_summary_rows}
    warnings: list[str] = []
    empty_bins = [label for label in bin_order if tokens_by_label.get(label, 0) == 0]
    if empty_bins:
        warnings.append(f"Empty bins: {', '.join(empty_bins)}")

    nonempty_items = [(label, tokens) for label, tokens in tokens_by_label.items() if tokens > 0]
    if nonempty_items:
        min_label, min_tokens = min(nonempty_items, key=lambda x: x[1])
        max_label, max_tokens = max(nonempty_items, key=lambda x: x[1])
        ratio = max_tokens / min_tokens if min_tokens else None
        if ratio is not None and ratio >= 5 and args.balance_mode == "none":
            warnings.append(
                f"Token imbalance across bins is high ({max_label} / {min_label} = {ratio:.2f})."
            )
        elif args.balance_mode == "equal_tokens" and ratio is not None and ratio > 1.05:
            warnings.append(
                f"Balanced bins are still not perfectly equal in tokens because songs are indivisible ({max_label} / {min_label} = {ratio:.3f})."
            )
    else:
        min_label = max_label = None
        min_tokens = max_tokens = 0
        ratio = None

    missing_targets = {}
    for target in targets:
        missing = [label for label in bin_order if token_counts_by_bin[label].get(target, 0) == 0]
        if missing:
            missing_targets[target] = missing
    if missing_targets:
        warnings.append("Some target words are absent from one or more bins.")

    sanity_summary = {
        "bin_labels": bin_order,
        "warnings": warnings,
        "missing_targets": missing_targets,
        "token_imbalance": {
            "min_bin": min_label,
            "min_tokens": min_tokens,
            "max_bin": max_label,
            "max_tokens": max_tokens,
            "max_over_min_ratio": round(ratio, 4) if ratio else None,
        },
        "balance": balance_summary,
        "threshold_summary": {
            str(thr): {
                "shared_vocab_all_bins": next(row["shared_vocab_all_bins"] for row in shared_rows if row["threshold"] == thr),
                "per_bin_vocab": {
                    row["bin_label"]: row["vocab_at_or_above_threshold"]
                    for row in threshold_rows if row["threshold"] == thr
                },
            }
            for thr in thresholds
        },
        "interpretation_notes": [
            "Use bin_summary.csv to compare corpus size and token-quality diagnostics across the requested bins.",
            "Use target_word_counts_by_bin.csv to check whether key analysis words remain available after rebinning or balancing.",
            "Use threshold_coverage_by_bin.csv and shared_vocab_intersection.csv to anticipate stability for later embedding alignment and focused analysis.",
            "The gzipped files in sentences_by_bin/ are the training-ready text corpora for the same bin specification.",
            "If balance_mode is equal_tokens, consult balance_by_bin.csv and balance_by_genre.csv to confirm how closely downsampled bins match the shared token budget and original within-bin genre mix.",
            "If balance_mode is genre_fixed_quotas, consult balance_summary.json and balance_by_genre.csv to confirm the retained genres and the realized per-bin song quotas.",
        ],
    }
    with open(output_dir / "sanity_summary.json", "w", encoding="utf-8") as fh:
        json.dump(sanity_summary, fh, indent=2, ensure_ascii=False)

    print("Done.")
    print(f"Run dir:        {output_dir}")
    print(f"Sentence files: {output_dir / 'sentences_by_bin'}")
    print(f"Warnings:       {len(warnings)}")
    for warning in warnings:
        print(f" - {warning}")


if __name__ == "__main__":
    main()
