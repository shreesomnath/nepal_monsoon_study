"""Step 82b: workflow diagram, plain journal style (white boxes, thin black lines, no fills).
Three columns follow the three series that are compared: rainfall-based (H1), declared, circulation-based (H2).
Output: figures/manuscript_R1/Fig2_workflow.pdf, .png (600 dpi).

Author: Somnath Luitel
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "manuscript_R1"
OUT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

INK, GREY = "#222222", "#6E6E6E"
MM = 1 / 25.4
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "text.color": INK, "pdf.fonttype": 42})
W, H = 180, 118
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
LS = 3.1   # line spacing (mm)


def box(x, y, w, h, title, body="", dashed=False, size=7):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=GREY if dashed else INK, lw=0.6, ls=(0, (3, 2)) if dashed else "-"))
    lines = [(title, "bold")] + [(b, "normal") for b in body.split("\n") if b]
    n = len(lines)
    for i, (t, wt) in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (i - (n - 1) / 2) * LS, t, ha="center", va="center", fontsize=size, fontweight=wt)


def arrow(x0, y0, x1, y1, dashed=False):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=GREY if dashed else INK, lw=0.6, ls=(0, (3, 2)) if dashed else "-",
                                shrinkA=0, shrinkB=0, mutation_scale=6))


def line(xs, ys):
    ax.plot(xs, ys, color=INK, lw=0.6, solid_capstyle="butt")


# column headings
for xc, t in ((46, "Rainfall"), (112, "Declared"), (157, "Circulation")):
    ax.text(xc, 3, t, ha="center", va="center", fontsize=7.5, style="italic", color=GREY)

# row 1: data
box(4, 7, 40, 14, "DHM rain gauges", "277 stations, daily, 1980–2023;\nquality-control codes")
box(48, 7, 40, 14, "ERA5 rainfall and NOAA OLR", "station cells (0.25°);\nfour cells (2.5°), eastern Nepal")
box(94, 7, 36, 14, "DHM bulletins", "declared withdrawal,\neastern Nepal, 1968–2024")
box(136, 7, 40, 14, "ERA5 circulation", "temperature, winds, water vapour,\nmoisture-flux divergence")

# row 2: yearly dates
box(4, 31, 48, 16, "Rainfall-based withdrawal", "each station-year: WiKS change point;\ntwo-knot fit to cumulative rainfall")
box(58, 31, 30, 16, "Checks", "synthetic, resampled and\nblock-shuffled seasons;\nsplit-half reliability", dashed=True, size=6.5)
box(94, 31, 36, 16, "Declared withdrawal", "one date per year")
box(136, 31, 40, 16, "Circulation-based withdrawal", "TTG reversal;\nend of moisture-flux\nconvergence, eastern Nepal")
arrow(24, 21, 24, 31)
arrow(68, 21, 68, 26); line([68, 68], [26, 26]); line([28, 68], [26, 26]); arrow(28, 26, 28, 31)
arrow(112, 21, 112, 31)
arrow(156, 21, 156, 31)
arrow(52, 39, 58, 39, dashed=True)

# row 3: composites
box(4, 57, 84, 14, "Fixed-station composites (median of station dates)",
    "primary: East province group (109 stations), east of 86°E (52)\ncontext: all stations (213)")
arrow(28, 47, 28, 57)

# row 4: difference series
box(22, 81, 66, 12, "Declared minus rainfall-based", "drift of the declaration against the rains")
box(104, 81, 66, 12, "Declared minus circulation-based", "drift of the declaration against the circulation")
arrow(46, 71, 46, 81)
line([112, 112], [47, 76]); line([72, 144], [76, 76]); arrow(72, 76, 72, 81); arrow(144, 76, 144, 81)
line([156, 156], [47, 72]); line([156, 160], [72, 72]); arrow(160, 72, 160, 81)

# row 5: inference
box(22, 101, 148, 13, "1981–2017: Theil-Sen trend, step after 1997, moving-block bootstrap intervals",
    "H1, H2: trends of the rainfall and circulation dates.  H3: drift of the declared date against both")
arrow(55, 93, 55, 101); arrow(137, 93, 137, 101)
ax.text(4, 107.5, "2018–2023\nanalysed\nseparately", ha="left", va="center", fontsize=6.3, color=GREY, linespacing=1.25)

for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
    fig.savefig(OUT / f"Fig2_workflow.{ext}", **kw)
print("saved", OUT / "Fig2_workflow.png")
