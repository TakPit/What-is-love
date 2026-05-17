#!/usr/bin/env python3
"""
Make presentation-ready semantic-axis trajectory plots on a black background.

Default use case for the diachronic lyrics project:
- compare all-corpus vs within-genre runs
- use a Phase 2 config such as config5
- plot the field mean plus all target words for one semantic axis

The script reads:
  results/phase2/semantic_axes/<RUN_ID>/<CONFIG>/<CONFIG>.field_summary.csv
and a target time-series CSV in the same folder. It auto-detects common names
and required columns.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd


FIELD_COLOR = "#ffc7c7"   # pale pink from the genre-share chart
GRID_COLOR = "#6f6f6f"
TEXT_COLOR = "#f2f2f2"
MUTED_TEXT = "#d8d8d8"
BACKGROUND = "#000000"

# Red/pink palette close to the reference genre-share graph.
TARGET_PALETTE = [
    "#ff5f62",  # coral red
    "#ff8a8a",  # soft coral
    "#e60000",  # vivid red
    "#b30000",  # deep red
    "#7a0000",  # dark burgundy
    "#ffb3b3",  # light pink
    "#ff3030",  # bright red
    "#990000",  # wine
]

# Stable assignment for common target words, so colors remain consistent.
TARGET_COLOR_BY_WORD = {
    "love": "#ff5f62",
    "heart": "#ff8a8a",
    "baby": "#e60000",
    "lover": "#b30000",
    "sweetheart": "#7a0000",
    "desire": "#ff3030",
    "kiss": "#ffb3b3",
}

TARGET_FILE_CANDIDATES = [
    "{config}.target_scores.csv",
    "{config}.target_axis_scores.csv",
    "{config}.target_axis_timeseries.csv",
    "{config}.target_timeseries.csv",
    "{config}.scores_long.csv",
    "{config}.axis_scores.csv",
    "{config}.target_scores_by_label.csv",
    "target_scores.csv",
    "target_axis_scores.csv",
    "target_axis_timeseries.csv",
]

SCORE_COLUMNS = [
    "score",
    "axis_score",
    "target_score",
    "semantic_axis_score",
    "cosine_score",
    "projection_score",
]
LABEL_COLUMNS = ["label", "bin_label", "decade", "time_bin", "period"]
TARGET_COLUMNS = ["target", "word", "item"]
AXIS_COLUMNS = ["axis_id", "axis", "axis_name"]


def parse_run_arg(value: str) -> Tuple[str, str]:
    """Parse name=run_id."""
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            f"Run must be formatted as name=RUN_ID, got: {value}"
        )
    name, run_id = value.split("=", 1)
    name = name.strip()
    run_id = run_id.strip()
    if not name or not run_id:
        raise argparse.ArgumentTypeError(
            f"Run must be formatted as name=RUN_ID, got: {value}"
        )
    return name, run_id


def pretty_run_name(name: str) -> str:
    """Convert internal run labels into presentation labels."""
    s = str(name).strip()
    aliases = {
        "all_corpus": "all genres",
        "all-corpus": "all genres",
        "allcorpus": "all genres",
        "all_genres": "all genres",
    }
    key = s.lower().replace(" ", "_")
    if key in aliases:
        return aliases[key]
    return s.replace("_", " ")


def pretty_axis_title(axis_id: str) -> str:
    """Presentation title for known semantic axes."""
    aliases = {
        "romance_vs_desire": "romance (+) vs desire (-)",
        "affection_vs_conflict": "affection (+) vs conflict (-)",
        "permanence_vs_transience": "permanence (+) vs transience (-)",
    }
    return aliases.get(str(axis_id), str(axis_id).replace("_", " "))


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def find_first_col(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    lower_to_original = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_to_original:
            return lower_to_original[cand.lower()]
    return None


def pretty_bin_label(label: str) -> str:
    s = str(label)
    if "_" in s:
        first = s.split("_", 1)[0]
        if first.isdigit() and len(first) == 4:
            return f"{first}s"
    if s.isdigit() and len(s) == 4:
        return f"{s}s"
    return s


def sortable_bin_key(label: str) -> Tuple[int, str]:
    s = str(label)
    for part in s.replace("-", "_").split("_"):
        if part.isdigit() and len(part) == 4:
            return (int(part), s)
    return (10**9, s)


def phase2_dir(project_root: Path, run_id: str, config: str) -> Path:
    return project_root / "results" / "phase2" / "semantic_axes" / run_id / config


def read_field_series(project_root: Path, run_id: str, config: str, axis_id: str) -> pd.DataFrame:
    p2 = phase2_dir(project_root, run_id, config)
    field_path = p2 / f"{config}.field_summary.csv"
    if not field_path.exists():
        raise FileNotFoundError(f"Missing field summary: {field_path}")

    df = normalize_columns(pd.read_csv(field_path))
    required = {"axis_id", "label", "mean_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{field_path} missing columns: {sorted(missing)}")

    out = df[df["axis_id"].astype(str) == axis_id].copy()
    if out.empty:
        axes = sorted(df["axis_id"].astype(str).unique())
        raise ValueError(f"Axis {axis_id!r} not found in {field_path}. Available: {axes}")

    out["label"] = out["label"].astype(str)
    out["field_mean"] = pd.to_numeric(out["mean_score"], errors="coerce")
    out = out[["label", "field_mean"]].dropna()
    out = out.sort_values("label", key=lambda s: s.map(sortable_bin_key))
    return out


def describe_csvs(p2: Path) -> str:
    lines = []
    for csv_path in sorted(p2.glob("*.csv")):
        try:
            df = pd.read_csv(csv_path, nrows=2)
            cols = ", ".join(map(str, df.columns))
        except Exception as exc:  # pragma: no cover
            cols = f"<could not read: {exc}>"
        lines.append(f"  - {csv_path.name}: {cols}")
    return "\n".join(lines) if lines else "  <no CSV files found>"


def detect_target_timeseries_file(p2: Path, config: str) -> Path:
    for template in TARGET_FILE_CANDIDATES:
        candidate = p2 / template.format(config=config)
        if candidate.exists():
            try:
                df = normalize_columns(pd.read_csv(candidate, nrows=10))
            except Exception:
                continue
            if (
                find_first_col(df, AXIS_COLUMNS)
                and find_first_col(df, LABEL_COLUMNS)
                and find_first_col(df, TARGET_COLUMNS)
                and find_first_col(df, SCORE_COLUMNS)
            ):
                return candidate

    for candidate in sorted(p2.glob("*.csv")):
        if candidate.name.endswith("field_summary.csv"):
            continue
        if candidate.name.endswith("target_trajectory_summary.csv"):
            continue
        try:
            df = normalize_columns(pd.read_csv(candidate, nrows=10))
        except Exception:
            continue
        if (
            find_first_col(df, AXIS_COLUMNS)
            and find_first_col(df, LABEL_COLUMNS)
            and find_first_col(df, TARGET_COLUMNS)
            and find_first_col(df, SCORE_COLUMNS)
        ):
            return candidate

    raise FileNotFoundError(
        "Could not find a target time-series CSV with columns like "
        "axis_id, label/bin_label, target, score.\n"
        f"Looked in: {p2}\n"
        "Available CSV files:\n"
        f"{describe_csvs(p2)}"
    )


def read_target_timeseries(
    project_root: Path,
    run_id: str,
    config: str,
    axis_id: str,
    requested_targets: Optional[Sequence[str]],
) -> pd.DataFrame:
    p2 = phase2_dir(project_root, run_id, config)
    target_path = detect_target_timeseries_file(p2, config)
    df = normalize_columns(pd.read_csv(target_path))

    axis_col = find_first_col(df, AXIS_COLUMNS)
    label_col = find_first_col(df, LABEL_COLUMNS)
    target_col = find_first_col(df, TARGET_COLUMNS)
    score_col = find_first_col(df, SCORE_COLUMNS)
    if not all([axis_col, label_col, target_col, score_col]):
        raise ValueError(
            f"{target_path} does not have required target time-series columns. "
            f"Columns: {list(df.columns)}"
        )

    out = df[df[axis_col].astype(str) == axis_id].copy()
    if out.empty:
        axes = sorted(df[axis_col].astype(str).unique())
        raise ValueError(f"Axis {axis_id!r} not found in {target_path}. Available: {axes}")

    out["target"] = out[target_col].astype(str).str.lower()
    if requested_targets:
        wanted = {t.lower() for t in requested_targets}
        out = out[out["target"].isin(wanted)].copy()
        missing = sorted(wanted - set(out["target"].unique()))
        if missing:
            available = sorted(df[target_col].astype(str).str.lower().unique())
            raise ValueError(
                f"Requested targets not found for axis {axis_id!r} in {target_path}: {missing}. "
                f"Available targets include: {available[:30]}"
            )

    out["label"] = out[label_col].astype(str)
    out["score"] = pd.to_numeric(out[score_col], errors="coerce")
    out = out[["label", "target", "score"]].dropna()
    out = out.sort_values(["target", "label"], key=lambda s: s.map(sortable_bin_key) if s.name == "label" else s)
    return out


def merge_field_and_targets(field: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    wide = targets.pivot_table(index="label", columns="target", values="score", aggfunc="mean").reset_index()
    merged = field.merge(wide, on="label", how="inner")
    if merged.empty:
        raise ValueError("No overlapping bin labels between field mean and target series.")
    merged = merged.sort_values("label", key=lambda s: s.map(sortable_bin_key))
    merged["pretty_label"] = merged["label"].map(pretty_bin_label)
    return merged


def get_target_columns(data_by_name: Dict[str, pd.DataFrame]) -> List[str]:
    seen = set()
    cols: List[str] = []
    preferred = ["love", "heart", "lover", "baby", "sweetheart", "desire", "kiss"]
    all_cols = []
    for df in data_by_name.values():
        for col in df.columns:
            if col not in {"label", "pretty_label", "field_mean"}:
                all_cols.append(str(col))
    for col in preferred + sorted(set(all_cols)):
        if col in all_cols and col not in seen:
            cols.append(col)
            seen.add(col)
    return cols


def setup_dark_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(BACKGROUND)
    ax.grid(True, axis="y", color=GRID_COLOR, alpha=0.24, linewidth=0.8)
    ax.grid(True, axis="x", color=GRID_COLOR, alpha=0.12, linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(1.0)
    ax.tick_params(colors=MUTED_TEXT, labelsize=11)
    ax.yaxis.label.set_color(MUTED_TEXT)
    ax.xaxis.label.set_color(MUTED_TEXT)


def target_color(word: str, idx: int) -> str:
    return TARGET_COLOR_BY_WORD.get(word.lower(), TARGET_PALETTE[idx % len(TARGET_PALETTE)])


def plot_single_panel(ax: plt.Axes, data: pd.DataFrame, title: str, target_cols: List[str]) -> None:
    x = list(range(len(data)))
    ax.plot(
        x,
        data["field_mean"],
        color=FIELD_COLOR,
        linewidth=4.0,
        marker="o",
        markersize=5.5,
        label="field mean",
        zorder=10,
    )
    for idx, target in enumerate(target_cols):
        if target not in data.columns:
            continue
        ax.plot(
            x,
            data[target],
            color=target_color(target, idx),
            linewidth=2.3,
            marker="o",
            markersize=4.5,
            alpha=0.95,
            label=target,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(data["pretty_label"].tolist())
    ax.set_title(title, color=TEXT_COLOR, fontsize=15, fontweight="bold", pad=10)
    setup_dark_axis(ax)

    field_delta = data["field_mean"].iloc[-1] - data["field_mean"].iloc[0]
    ax.text(
        0.02,
        0.94,
        f"field Δ {field_delta:+.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=MUTED_TEXT,
        fontsize=10,
    )


def set_shared_ylim(axes: List[plt.Axes], series: List[pd.DataFrame], target_cols: List[str]) -> None:
    values: List[float] = []
    for df in series:
        values.extend(df["field_mean"].astype(float).tolist())
        for target in target_cols:
            if target in df.columns:
                values.extend(df[target].dropna().astype(float).tolist())
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi):
        lo -= 0.05
        hi += 0.05
    pad = max(0.025, (hi - lo) * 0.15)
    for ax in axes:
        ax.set_ylim(lo - pad, hi + pad)
        ax.axhline(0, color="#bbbbbb", alpha=0.22, linewidth=1.0)


def safe_filename_piece(text: str) -> str:
    out = str(text).strip().replace(" ", "_")
    keep = []
    for ch in out:
        if ch.isalnum() or ch in {"_", "-"}:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def save_individual_plots(
    out_dir: Path,
    config: str,
    axis_id: str,
    data_by_name: Dict[str, pd.DataFrame],
    target_cols: List[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in data_by_name.items():
        fig, ax = plt.subplots(figsize=(9.5, 5.4), facecolor=BACKGROUND)
        plot_single_panel(ax, data, name, target_cols)
        set_shared_ylim([ax], [data], target_cols)
        ax.set_ylabel("Semantic-axis score", color=MUTED_TEXT, fontsize=12)
        handles, labels = ax.get_legend_handles_labels()
        leg = fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(4, len(labels)),
            frameon=False,
            fontsize=10.5,
            bbox_to_anchor=(0.5, -0.01),
        )
        for txt in leg.get_texts():
            txt.set_color(TEXT_COLOR)
        fig.suptitle(
            pretty_axis_title(axis_id),
            color=TEXT_COLOR,
            fontsize=18,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=[0, 0.10, 1, 0.92])
        safe_name = safe_filename_piece(name)
        out_path = out_dir / f"{config}_{axis_id}_{safe_name}_field_all_targets.png"
        fig.savefig(out_path, dpi=220, facecolor=BACKGROUND, bbox_inches="tight")
        plt.close(fig)
        print(f"[ok] wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot semantic-axis field mean and all target words on a dark background."
    )
    parser.add_argument("--project-root", default=".", help="Project root folder")
    parser.add_argument("--config", required=True, help="Config label, e.g. config5")
    parser.add_argument("--axis", default="romance_vs_desire", help="Axis id to plot")
    parser.add_argument(
        "--targets",
        nargs="*",
        default=None,
        help="Targets to plot. Omit this option, or pass all, to plot every target found.",
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        type=parse_run_arg,
        help="Run to plot, formatted as display_name=RUN_ID. Repeat for multiple runs.",
    )
    parser.add_argument("--output", required=True, help="Output PNG path for the combined figure")
    parser.add_argument("--title", default=None, help="Main figure title")
    parser.add_argument(
        "--individual-dir",
        default=None,
        help="Optional folder where one individual PNG per run is also saved.",
    )
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    requested_targets: Optional[List[str]]
    if args.targets is None or len(args.targets) == 0:
        requested_targets = None
    elif len(args.targets) == 1 and args.targets[0].lower() == "all":
        requested_targets = None
    else:
        requested_targets = args.targets

    data_by_name: Dict[str, pd.DataFrame] = {}
    errors: List[str] = []

    for display_name, run_id in args.run:
        try:
            field = read_field_series(project_root, run_id, args.config, args.axis)
            targets = read_target_timeseries(
                project_root, run_id, args.config, args.axis, requested_targets
            )
            data_by_name[pretty_run_name(display_name)] = merge_field_and_targets(field, targets)
        except Exception as exc:
            errors.append(f"[{display_name} | {run_id}] {exc}")

    if errors:
        print("\n[ERROR] Could not load all requested runs:\n", file=sys.stderr)
        for err in errors:
            print(err, file=sys.stderr)
        sys.exit(1)

    target_cols = get_target_columns(data_by_name)
    if not target_cols:
        print("[ERROR] No target columns found to plot.", file=sys.stderr)
        sys.exit(1)

    n = len(data_by_name)
    ncols = 2 if n > 1 else 1
    nrows = math.ceil(n / ncols)
    fig_w = 14 if ncols == 2 else 9.5
    fig_h = 5.1 * nrows + 1.15

    fig, axes_arr = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), facecolor=BACKGROUND)
    if n == 1:
        axes = [axes_arr]
    else:
        axes = list(axes_arr.flat)

    for ax, (display_name, data) in zip(axes, data_by_name.items()):
        plot_single_panel(ax, data, display_name, target_cols)

    for ax in axes[n:]:
        ax.set_visible(False)

    set_shared_ylim(axes[:n], list(data_by_name.values()), target_cols)
    for idx, ax in enumerate(axes[:n]):
        if idx % ncols == 0:
            ax.set_ylabel("Semantic-axis score", color=MUTED_TEXT, fontsize=12)

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(6, len(labels)),
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.018),
    )
    for txt in leg.get_texts():
        txt.set_color(TEXT_COLOR)

    title = args.title or pretty_axis_title(args.axis)
    fig.suptitle(title, color=TEXT_COLOR, fontsize=22, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0.03, 0.095, 1.0, 0.93])
    fig.savefig(output_path, dpi=220, facecolor=BACKGROUND, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {output_path}")

    if args.individual_dir:
        indiv_dir = Path(args.individual_dir)
        if not indiv_dir.is_absolute():
            indiv_dir = project_root / indiv_dir
        save_individual_plots(indiv_dir, args.config, args.axis, data_by_name, target_cols)


if __name__ == "__main__":
    main()
