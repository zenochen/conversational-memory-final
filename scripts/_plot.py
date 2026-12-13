"""Shared figure style for the report (light background, print friendly).

Colors follow the entity everywhere in the report:
  StreamingLLM k=4 / streaming cache -> blue, window k=0 -> orange, full cache -> aqua.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"stream": "#2a78d6", "window": "#eb6834", "full": "#1baf7a"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def style_axes(ax):
    ax.set_facecolor("#fcfcfb")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def end_labels(ax, items, min_gap_pt=10):
    """Direct labels at the ends of lines, nudged apart vertically so they never overlap.

    items: list of (x, y, text). Labels use text ink; the line next to each carries identity.
    """
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    px_per_pt = fig.dpi / 72.0
    min_gap_px = min_gap_pt * px_per_pt
    to_px = ax.transData.transform
    pts = sorted(((to_px((x, y))[1], x, y, t) for x, y, t in items))
    placed = []
    for py, x, y, t in pts:
        if placed and py - placed[-1] < min_gap_px:
            py = placed[-1] + min_gap_px
        placed.append(py)
        dy_pt = (py - to_px((x, y))[1]) / px_per_pt
        ax.annotate(t, (x, y), xytext=(4, dy_pt), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK2, annotation_clip=False)


def legend_above(ax, ncol):
    """Legend in one row above the plot area, so it never covers data."""
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=ncol, handlelength=1.6, borderaxespad=0.2)


def new_figure(n_panels=1, width_per_panel=5.2, height=3.4):
    fig, axes = plt.subplots(1, n_panels, figsize=(width_per_panel * n_panels, height),
                             facecolor="#fcfcfb", squeeze=False)
    for ax in axes[0]:
        style_axes(ax)
    return fig, list(axes[0])
