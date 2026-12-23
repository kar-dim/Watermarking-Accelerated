r"""\brief Shared style of the README figures, white background, Computer Modern text and thin strokes.
Blue marks GPU work, orange marks CPU work.
\author Dimitris Karatzas
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


TEXT = "#18232d"
MUTED = "#6b7782"
GRID = "#dfe4e8"
AXIS = "#b9c2ca"
DASHED = (0, (3, 2))

# fill and stroke of a box
GPU = ("#edf3f7", "#5c7183")
CPU = ("#fff1e5", "#914b25")
EITHER = ("white", "#6b7782")

# the gold is under 3:1 contrast on white, its bars need a printed value
SERIES = {"cuda": "#2f6ea6", "opencl": "#c9a03a", "eigen": "#ad5b28"}

WIDTH = 500.0
MARGIN = 2.5
TITLE_SIZE = 10.3
NAME_SIZE = 9.1
LABEL_SIZE = 8.15
VALUE_SIZE = 7.2


def _font_family() -> list[str]:
    # matplotlib does not search the per-user font folder on every setup
    user_fonts = Path.home() / "AppData/Local/Microsoft/Windows/Fonts"
    for path in user_fonts.glob("cmu.serif-*.ttf"):
        font_manager.fontManager.addfont(path)
    names = {font.name for font in font_manager.fontManager.ttflist}
    return ["CMU Serif"] if "CMU Serif" in names else ["cmr10", "DejaVu Serif"]


plt.rcParams["font.family"] = _font_family()
# cmr10 has no minus sign of its own
plt.rcParams["axes.formatter.use_mathtext"] = True
# the regular CMU Serif file calls itself medium and matplotlib reports it on every run
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["mathtext.fontset"] = "cm"
# readers do not have the font, the SVG files store the text as outlines
plt.rcParams["svg.fonttype"] = "path"
# fixed ids keep the SVG files identical between runs
plt.rcParams["svg.hashsalt"] = "watermarking"


def new_figure(width: float, height: float):
    """Figure with a size in points."""
    return plt.figure(figsize=(width / 72, height / 72))


def new_canvas():
    """Drawing area measured in points from the top left corner, y is negative. finish_canvas sets its height."""
    figure = new_figure(WIDTH, 100)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_xlim(0, WIDTH)
    axes.axis("off")
    return figure, axes


def finish_canvas(figure, axes, bottom):
    """Cut the canvas a little below the lowest part of the drawing."""
    figure.set_size_inches(WIDTH / 72, (2 * MARGIN - bottom) / 72)
    axes.set_ylim(bottom - MARGIN, MARGIN)
    return figure


def write(axes, x, y, text, size=LABEL_SIZE, color=TEXT, align="center", bold=False, **extra):
    axes.text(x, y, text, ha=align, va="center", fontsize=size, color=color, fontweight="bold" if bold else "normal", **extra)


def outline(axes, left, bottom, width, height, kind, dashed=False):
    fill, stroke = kind
    axes.add_patch(FancyBboxPatch((left, bottom), width, height, boxstyle="round,pad=0,rounding_size=3.5", facecolor=fill, edgecolor=stroke,
                                  linewidth=0.8, linestyle=DASHED if dashed else "solid"))


def box(axes, left, bottom, width, height, name, note=None, kind=GPU, dashed=False, size=NAME_SIZE):
    """Rounded box with a centered name and an optional smaller line below it."""
    outline(axes, left, bottom, width, height, kind, dashed)
    center, middle = left + width / 2, bottom + height / 2
    write(axes, center, middle + (5.2 if note else 0), name, size)
    if note:
        write(axes, center, middle - 5.4, note, LABEL_SIZE, kind[1])


def arrow(axes, start, end, color=GPU[1], dashed=False):
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, linewidth=0.86, color=color, shrinkA=0, shrinkB=0,
                                   linestyle=DASHED if dashed else "solid"))


def route(axes, points, color=GPU[1]):
    """Line through the points with an arrow head on its last part."""
    axes.plot(*zip(*points[:-1]), color=color, linewidth=0.86, solid_joinstyle="miter", solid_capstyle="projecting")
    arrow(axes, points[-2], points[-1], color)


def rule(axes, y, left, right):
    axes.plot([left, right], [y, y], color=CPU[1], linewidth=0.8, linestyle=DASHED)


def cell(axes, left, bottom, width, height, kind):
    axes.add_patch(Rectangle((left, bottom), width, height, facecolor=kind[0], edgecolor=kind[1], linewidth=0.7))


def key(axes, y, entries, left=MARGIN, gap=16.0):
    """Row of box samples with their meaning, returns where the next entry starts."""
    x = left
    for text, kind in entries:
        axes.add_patch(FancyBboxPatch((x, y - 3.5), 12, 7, boxstyle="round,pad=0,rounding_size=1.5", facecolor=kind[0], edgecolor=kind[1], linewidth=0.8))
        write(axes, x + 16, y, text, color=MUTED, align="left")
        x += 16 + text_width(axes, text, LABEL_SIZE) + gap
    return x


def text_width(axes, text, size):
    """Width of a line of text in points."""
    sample = axes.text(0, 0, text, fontsize=size)
    width = sample.get_window_extent(axes.figure.canvas.get_renderer()).width * 72 / axes.figure.dpi
    sample.remove()
    return width


def place_axes(figure, left, bottom, width, height):
    """Chart axes at a position in points."""
    full_width, full_height = figure.get_size_inches() * 72
    return figure.add_axes((left / full_width, bottom / full_height, width / full_width, height / full_height))


def bars(axes, positions, values, height, color):
    """Horizontal bars with their value next to them."""
    axes.barh(positions, values, height, color=color, linewidth=0, zorder=3)
    for position, value in zip(positions, values):
        axes.annotate(f"{value:,.0f}", (value, position), xytext=(3, 0), textcoords="offset points", va="center_baseline", ha="left", fontsize=VALUE_SIZE,
                      color=TEXT, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4}, zorder=2)


def panel_title(axes, text):
    axes.set_title(text, loc="left", fontsize=NAME_SIZE, fontweight="bold", color=TEXT, pad=5)


def style_bars(axes):
    """Horizontal bar chart with vertical grid lines only."""
    axes.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    axes.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.tick_params(axis="x", labelsize=LABEL_SIZE, colors=MUTED, length=2.5, width=0.6)
    axes.tick_params(axis="y", labelsize=LABEL_SIZE, colors=TEXT, length=0)
    axes.grid(axis="x", color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)
    axes.spines["bottom"].set_linewidth(0.6)


def legend(figure, entries, columns):
    """Legend at the top left corner from (label, color) pairs."""
    handles = [Patch(color=color, label=label) for label, color in entries]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(MARGIN / (figure.get_size_inches()[0] * 72), 1.0), ncol=columns, frameon=False,
                  fontsize=LABEL_SIZE, labelcolor=TEXT, handlelength=1.6, columnspacing=1.4, borderaxespad=0.2)


def save_png(figure, path: Path) -> None:
    figure.savefig(path, dpi=400, facecolor="white")
    plt.close(figure)


def save_svg(figure, target, title: str, description: str) -> None:
    metadata = {"Title": title, "Description": description, "Creator": None, "Date": None}
    figure.savefig(target, format="svg", facecolor="white", metadata=metadata)
    plt.close(figure)
