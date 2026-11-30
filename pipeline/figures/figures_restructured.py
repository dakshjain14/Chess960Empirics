"""Plotting functions for the restructured-paper figures (fig4-fig9):
time-per-move crossing lines, OTR/error-rate-by-band grid, within-player
slope chart, outcome-mix stacked bars, and the two simulation figures.
Additive -- does not modify pipeline/figures/figures.py. Same conventions
as that module (matplotlib, Okabe-Ito colourblind-safe hex, no in-image
title, single-column-ish width per the restructured paper's figure spec),
but also saves a PDF next to every PNG, as the new spec requires.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.config import CORPUS_COLORS, FIG_DPI, OKABE_ITO, OUTCOME_COLORS

_CORPUS_LABELS = {"freestyle": "Chess960", "standard": "Standard"}


def _corpus_label(corpus: str) -> str:
    return _CORPUS_LABELS.get(str(corpus).lower(), str(corpus))


def _corpus_color(corpus: str) -> str:
    return CORPUS_COLORS.get(str(corpus).lower(), OKABE_ITO["black"])


def save_png_and_pdf(fig: plt.Figure, output_path: str | Path, dpi: int = FIG_DPI) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"[figures_restructured] wrote {out} and {out.with_suffix('.pdf').name}")


# --------------------------------------------------------------------------- #
# Figure C -- crossing lines: time per move, opening vs. rest                  #
# --------------------------------------------------------------------------- #


_PANEL_TITLES = {
    ("classical", "90+30"): "Classical, 90+30 (players rated 2700+)",
    ("rapid", "10+5"): "Rapid, 10+5 (players rated 2700+)",
}


def time_crossing_plot(
    reference: pd.DataFrame,
    named_players: pd.DataFrame,
    output_path: str | Path,
    *,
    panels: tuple[tuple[str, str, str, float], ...] = (
        ("classical", "5400+30", "90+30", 1.0),
        ("rapid", "600+5", "10+5", 60.0),
    ),
    dpi: int = FIG_DPI,
    dodge: float = 0.05,
) -> plt.Figure:
    """Two panels, each one exact (format, tc_string) control, plotted in
    its own unit (unit_factor converts the source minutes-per-move value;
    1.0 = minutes, 60.0 = seconds). x = {"Moves 1-15", "Moves 16+"}.
    reference: one row per (format, tc_string, phase) with columns
    mean_chess960_value, ci_lower_chess960, ci_upper_chess960,
    mean_standard_value, ci_lower_standard, ci_upper_standard (already in
    the panel's plotted unit). named_players: one row per (player, format,
    tc_string, corpus) with n_games, opening_value, rest_value (also
    already in the plotted unit) -- each player is drawn in BOTH corpora
    wherever they have qualifying rows, never pooled across tc_strings.
    The two group lines (with their intervals) are shifted `dodge` x-units
    left (Chess960) and right (standard) of each tick; individual players
    stay on the tick, so their dashed lines and points are not covered."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5, 3.3), sharey=False)
    if len(panels) == 1:
        axes = [axes]
    x_pos = {"opening_1_15": 0, "rest_16plus": 1}
    x_labels = ["Moves 1-15", "Moves 16+"]

    for ax, (fmt, tc, tc_note, _unit_factor) in zip(axes, panels):
        unit_label = "seconds per move" if fmt == "rapid" else "minutes per move"
        rdf = reference[(reference.format == fmt) & (reference.tc_string == tc)]
        for corpus in ("freestyle", "standard"):
            prefix = "chess960" if corpus == "freestyle" else "standard"
            ys, los, his = [], [], []
            for phase in ("opening_1_15", "rest_16plus"):
                row = rdf[rdf.phase == phase]
                if row.empty:
                    ys.append(np.nan); los.append(np.nan); his.append(np.nan)
                    continue
                r = row.iloc[0]
                ys.append(r[f"mean_{prefix}_value"])
                los.append(r[f"ci_lower_{prefix}"])
                his.append(r[f"ci_upper_{prefix}"])
            color = _corpus_color(corpus)
            shift = -dodge if corpus == "freestyle" else dodge
            xs = [x_pos["opening_1_15"] + shift, x_pos["rest_16plus"] + shift]
            ax.plot(xs, ys, color=color, linewidth=2.5, marker="o", markersize=6,
                    label=_corpus_label(corpus), zorder=3)
            for x, y, lo, hi in zip(xs, ys, los, his):
                if pd.notna(lo) and pd.notna(hi):
                    ax.plot([x, x], [lo, hi], color=color, linewidth=1.5, zorder=2)

        players = named_players[(named_players.format == fmt) & (named_players.tc_string == tc)]
        for name in players["player"].unique():
            if players[players.player == name]["corpus"].nunique() < 2:
                continue  # one format only at this control: no comparison to show
            for corpus in ("freestyle", "standard"):
                prow = players[(players.player == name) & (players.corpus == corpus)]
                if prow.empty:
                    continue
                r = prow.iloc[0]
                xs_p = [x_pos["opening_1_15"], x_pos["rest_16plus"]]
                ys_p = [float(r["opening_value"]), float(r["rest_value"])]
                color = _corpus_color(corpus)
                ax.plot(xs_p, ys_p, color=color, linewidth=1.0, linestyle="--", zorder=2, alpha=0.9)
                ax.scatter(xs_p, ys_p, color=color, s=22, zorder=4, edgecolor="white", linewidth=0.5)
                short_name = name.split(",")[0] if "," in name else name.split()[-1]
                ax.annotate(f"{short_name} (n={int(r['n_games'])})",
                            (xs_p[-1], ys_p[-1]), textcoords="offset points",
                            xytext=(11, 2), fontsize=6.5, color=color)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_xlim(-0.3, 1.5)
        ax.set_title(_PANEL_TITLES.get((fmt, tc_note), f"{fmt.capitalize()} ({tc_note})"),
                     fontsize=10, fontweight="bold")
        ax.set_ylabel(unit_label, fontsize=9)
        ax.set_ylim(bottom=0)  # zero baseline, so the drop between phases reads at its true proportion
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    save_png_and_pdf(fig, output_path, dpi)
    return fig


# --------------------------------------------------------------------------- #
# Figure D -- OTR and opening errors per 100 moves, by rating band            #
# --------------------------------------------------------------------------- #


def band_metric_grid_plot(
    band_table: pd.DataFrame,
    output_path: str | Path,
    *,
    formats: tuple[str, ...] = ("classical", "rapid"),
    named_players: pd.DataFrame | None = None,
    dpi: int = FIG_DPI,
) -> plt.Figure:
    """named_players (optional): one row per (player, format, corpus) with band,
    otr_pct, n_games; drawn as labelled diamonds on the OTR row, only for players
    with both corpora in that format.

    2x2 grid: rows = {otr_pct, errors_per_100}, columns = format.
    band_table: one row per (format, band, corpus) with columns
    band_order (int), band (str label), otr_pct, otr_ci_lower, otr_ci_upper,
    errors_per_100, errors_ci_lower, errors_ci_upper."""
    fig, axes = plt.subplots(2, len(formats), figsize=(6.5, 6.0), sharex="col")
    row_specs = [("otr_pct", "OTR (%)"), ("errors_per_100", "errors ≥ 1 pawn\nper 100 moves (1-15)")]
    offset = 0.12
    label_jobs: list[tuple] = []  # named-player labels, placed after layout is final

    for col, fmt in enumerate(formats):
        fdf = band_table[band_table.format == fmt].sort_values("band_order")
        bands = fdf["band"].drop_duplicates().tolist()
        band_x = {b: i for i, b in enumerate(bands)}
        for row, (col_prefix, ylabel) in enumerate(row_specs):
            ax = axes[row][col]
            for corpus, dx in (("freestyle", -offset), ("standard", offset)):
                sub = fdf[fdf.corpus == corpus]
                xs = [band_x[b] + dx for b in sub["band"]]
                ci_prefix = col_prefix.split("_")[0]  # "otr_pct" -> "otr", "errors_per_100" -> "errors"
                ys = sub[col_prefix].to_numpy()
                lo = sub[f"{ci_prefix}_ci_lower"].to_numpy()
                hi = sub[f"{ci_prefix}_ci_upper"].to_numpy()
                color = _corpus_color(corpus)
                ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys] if len(lo) == len(ys) else None,
                            fmt="o", color=color, markersize=4, capsize=2, linewidth=1,
                            label=_corpus_label(corpus) if row == 0 and col == 0 else None)
            if row == 0 and named_players is not None:
                npf = named_players[named_players.format == fmt]
                for name in npf["player"].unique():
                    pdf = npf[npf.player == name]
                    if pdf["corpus"].nunique() < 2:
                        continue
                    short = name.split(",")[0] if "," in name else name.split()[-1]
                    # diamonds sit further out than the band markers so they do not cover them
                    for corpus, dx in (("freestyle", -2.6 * offset), ("standard", 2.6 * offset)):
                        r = pdf[pdf.corpus == corpus].iloc[0]
                        if r["band"] not in band_x:
                            continue
                        px, py = band_x[r["band"]] + dx, float(r["otr_pct"])
                        ax.scatter([px], [py], marker="D", s=30, facecolor="white", edgecolor=_corpus_color(corpus),
                                   linewidth=1.4, zorder=5)
                        label_jobs.append((ax, fdf, band_x, f"{short} (n={int(r['n_games'])})", px, py, _corpus_color(corpus)))
            if row == 0:
                ax.set_title(fmt.capitalize(), fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(axis="y", alpha=0.25, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if row == len(row_specs) - 1:
                ax.set_xticks(list(band_x.values()))
                ax.set_xticklabels(list(band_x.keys()), rotation=45, ha="right", fontsize=7)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()

    # Named-player labels: with the layout final, try a few positions per label and keep the
    # first that lies inside the panel and covers no band marker, interval, diamond or earlier label.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed: dict = {}
    for ax, fdf, band_x, label, px, py, color in label_jobs:
        obstacles = list(placed.setdefault(ax, []))
        for c2, dx2 in (("freestyle", -offset), ("standard", offset)):
            s2 = fdf[fdf.corpus == c2]
            for b2, lo2, hi2 in zip(s2["band"], s2["otr_ci_lower"], s2["otr_ci_upper"]):
                (x0, y0), (x1, y1) = ax.transData.transform([(band_x[b2] + dx2, lo2), (band_x[b2] + dx2, hi2)])
                obstacles.append((x0 - 3, y0 - 1, x1 + 3, y1 + 1))
        for ax2, _, _, _, qx, qy, _ in label_jobs:
            if ax2 is ax and (qx, qy) != (px, py):
                cx, cy = ax.transData.transform((qx, qy))
                obstacles.append((cx - 5, cy - 5, cx + 5, cy + 5))
        axbb = ax.get_window_extent()
        ann = None
        for xytext, ha, va in (((-6, 0), "right", "center"), ((-6, 4), "right", "bottom"), ((-6, -4), "right", "top"),
                               ((-14, -8), "right", "top"), ((-14, 8), "right", "bottom"),
                               ((-6, 12), "right", "bottom"), ((-6, -12), "right", "top"), ((-30, 0), "right", "center")):
            ann = ax.annotate(label, (px, py), textcoords="offset points", xytext=xytext, ha=ha, va=va,
                              fontsize=6, color=color, zorder=6)
            bb = ann.get_window_extent(renderer)
            inside = bb.x0 >= axbb.x0 + 2 and bb.y0 >= axbb.y0 + 4 and bb.y1 <= axbb.y1
            clear = all(bb.x1 < o[0] or bb.x0 > o[2] or bb.y1 < o[1] or bb.y0 > o[3] for o in obstacles)
            if inside and clear:
                break
            ann.remove()
            ann = None
        if ann is None:
            ann = ax.annotate(label, (px, py), textcoords="offset points", xytext=(-6, 0), ha="right", va="center",
                              fontsize=6, color=color, zorder=6)
        bb = ann.get_window_extent(renderer)
        placed[ax].append((bb.x0, bb.y0, bb.x1, bb.y1))
    save_png_and_pdf(fig, output_path, dpi)
    return fig


# --------------------------------------------------------------------------- #
# Figure E -- within-player slope chart                                       #
# --------------------------------------------------------------------------- #


def player_slope_chart(
    paired: dict[str, pd.DataFrame],
    output_path: str | Path,
    *,
    highlight_fide_ids: dict[str, str] | None = None,
    dpi: int = FIG_DPI,
) -> plt.Figure:
    """paired: {"classical": df, "rapid": df}, each from
    player_overlap.paired_comparison (columns fide_id,
    mean_opening_acpl_c960, mean_opening_acpl_std). One thin grey line per
    player (standard -> chess960), a bold median line, highlighted/labelled
    fide_ids if present."""
    highlight_fide_ids = highlight_fide_ids or {}
    fig, axes = plt.subplots(1, len(paired), figsize=(6.5, 3.6), sharey=False)
    if len(paired) == 1:
        axes = [axes]

    for ax, (fmt, df) in zip(axes, paired.items()):
        n = len(df)
        n_higher = int((df["mean_opening_acpl_c960"] > df["mean_opening_acpl_std"]).sum())
        for _, r in df.iterrows():
            is_highlight = str(r.get("fide_id", "")) in highlight_fide_ids
            color = "#CCCCCC" if not is_highlight else "#000000"
            lw = 0.6 if not is_highlight else 2.0
            z = 1 if not is_highlight else 4
            ax.plot([0, 1], [r["mean_opening_acpl_std"], r["mean_opening_acpl_c960"]],
                    color=color, linewidth=lw, alpha=0.6 if not is_highlight else 0.95, zorder=z)
            if is_highlight:
                label = highlight_fide_ids[str(r["fide_id"])]
                ax.annotate(label, (1, r["mean_opening_acpl_c960"]), textcoords="offset points",
                            xytext=(6, 0), fontsize=8, color="#000000", fontweight="bold")

        med_std = df["mean_opening_acpl_std"].median()
        med_c960 = df["mean_opening_acpl_c960"].median()
        ax.plot([0, 1], [med_std, med_c960], color="#7F7F7F", linewidth=3.5, zorder=3, label="median player")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Standard", "Chess960"], fontsize=9)
        ax.set_xlim(-0.15, 1.3)
        ax.set_title(fmt.capitalize(), fontsize=11, fontweight="bold")
        ax.set_ylabel("mean opening ACPL (centipawns)", fontsize=9)
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo, y_hi + 0.12 * (y_hi - y_lo))  # headroom so the count box clears the steepest lines
        ax.annotate(f"{n_higher} of {n} players higher in Chess960", xy=(0.02, 0.97),
                    xycoords="axes fraction", ha="left", va="top", fontsize=8,
                    bbox=dict(boxstyle="round", facecolor="white", edgecolor="#888888", alpha=0.9))
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.tight_layout()
    save_png_and_pdf(fig, output_path, dpi)
    return fig


# --------------------------------------------------------------------------- #
# Figure F -- outcome mix for near-equals                                     #
# --------------------------------------------------------------------------- #

_OUTCOME_COLORS = dict(OUTCOME_COLORS)


def outcome_mix_bars(outcome_table: pd.DataFrame, output_path: str | Path, dpi: int = FIG_DPI) -> plt.Figure:
    """Horizontal 100% stacked bars: outcome_table has one row per
    (format, corpus) with favourite_win_pct, draw_pct, underdog_win_pct, n."""
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bar_labels = []
    y = 0
    bar_h = 0.6
    segments = (("underdog_win", "underdog win"), ("draw", "draw"), ("favourite_win", "favorite win"))
    legend_handles = {}
    order = [("classical", "standard"), ("classical", "freestyle"), ("rapid", "standard"), ("rapid", "freestyle")]
    for fmt, corpus in order:
        row = outcome_table[(outcome_table.format == fmt) & (outcome_table.corpus == corpus)]
        if row.empty:
            y += 1
            continue
        row = row.iloc[0]
        left = 0.0
        for key, label in segments:
            val = float(row[f"{key}_pct"])
            bar = ax.barh(y, val, left=left, height=bar_h, color=_OUTCOME_COLORS[key], edgecolor="white", linewidth=0.6)
            if val >= 5:
                ax.text(left + val / 2, y, f"{val:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if key != "draw" else "#222222")
            legend_handles.setdefault(label, bar[0])
            left += val
        ax.text(101, y, f"n={int(row['n'])}", va="center", fontsize=8, color="#444444")
        bar_labels.append(f"{fmt.capitalize()} – {_corpus_label(corpus)}")
        y += 1

    ax.set_yticks(range(len(bar_labels)))
    ax.set_yticklabels(bar_labels, fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Share of games (%)", fontsize=9)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(list(legend_handles.values()), list(legend_handles.keys()),
              loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    save_png_and_pdf(fig, output_path, dpi)
    return fig


# --------------------------------------------------------------------------- #
# Figure G.3 -- draws per event histogram (Weissenhaus)                       #
# --------------------------------------------------------------------------- #


def draws_per_event_histogram(draws_fs: np.ndarray, draws_std: np.ndarray, output_path: str | Path, dpi: int = FIG_DPI) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    lo = int(min(draws_fs.min(), draws_std.min()))
    hi = int(max(draws_fs.max(), draws_std.max()))
    bins = np.arange(lo - 0.5, hi + 1.5, 1.0)
    for vals, corpus in ((draws_fs, "freestyle"), (draws_std, "standard")):
        color = _corpus_color(corpus)
        ax.hist(vals, bins=bins, histtype="step", linewidth=1.8, color=color, density=True, label=_corpus_label(corpus))
        ax.axvline(vals.mean(), color=color, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Draws per event (45 games)", fontsize=9)
    ax.set_ylabel("Share of simulated events", fontsize=9)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_png_and_pdf(fig, output_path, dpi)
    return fig
