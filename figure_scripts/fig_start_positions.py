"""fig_start_positions.py -- the standard starting position next to one
Chess960 starting position (BNRQKRNB). An illustration, not a result: it
reads no data. Kept in the pipeline so that every figure is produced by
run_all.sh.

Run:  PYTHONPATH=. .venv-pipeline/bin/python figure_scripts/fig_start_positions.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from pipeline.config import RESULTS_DIR

WHITE = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙"}
BLACK = {k: chr(ord(v) + 6) for k, v in WHITE.items()}
LIGHT, DARK = "#EEE4D2", "#B58863"
EXAMPLE_CHESS960 = "BNRQKRNB"  # bishops on opposite colours, king between the rooks


def _board(ax, back_rank: str, title: str) -> None:
    for f in range(8):
        for r in range(8):
            ax.add_patch(Rectangle((f, r), 1, 1, color=LIGHT if (f + r) % 2 else DARK, lw=0))
    glyph = dict(ha="center", va="center", fontsize=21, family="DejaVu Sans")
    for f, piece in enumerate(back_rank):
        for y, p in ((0.47, piece), (1.47, "P")):  # white: filled glyph under the outline glyph
            ax.text(f + 0.5, y, BLACK[p], color="white", **glyph)
            ax.text(f + 0.5, y, WHITE[p], color="black", **glyph)
        ax.text(f + 0.5, 6.47, BLACK["P"], **glyph)
        ax.text(f + 0.5, 7.47, BLACK[piece], **glyph)
        ax.text(f + 0.5, -0.35, "abcdefgh"[f], ha="center", va="center", fontsize=9, color="#444444")
    for r in range(8):
        ax.text(-0.3, r + 0.5, str(r + 1), ha="center", va="center", fontsize=9, color="#444444")
    ax.add_patch(Rectangle((0, 0), 8, 8, fill=False, lw=1, color="#333333"))
    ax.set_xlim(-0.6, 8.1); ax.set_ylim(-0.7, 8.1); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=11, pad=6)


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.45))
    _board(axes[0], "RNBQKBNR", "Standard chess (one position)")
    _board(axes[1], EXAMPLE_CHESS960, "Chess960 (one of 960 positions)")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02, wspace=0.08)
    out = RESULTS_DIR / "figures" / "fig_start_positions.png"
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"[fig_start_positions] wrote {out}")


if __name__ == "__main__":
    main()
