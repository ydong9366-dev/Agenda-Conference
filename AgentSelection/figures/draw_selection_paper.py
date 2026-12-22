from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUTPUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
                     "svg.fonttype": "none"})
figure, axes = plt.subplots(figsize=(18, 6))
figure.subplots_adjust(left=0.006, right=0.994, top=0.98, bottom=0.02)
axes.set(xlim=(0, 18), ylim=(0, 6))
axes.axis("off")
INK = "#243445"
BLUE = "#23638B"
GREEN = "#267568"
ORANGE = "#97621E"


def text(x, y, label, size=12, color=INK, weight="normal", ha="center"):
    axes.text(x, y, label, ha=ha, va="center", fontsize=size, color=color,
              weight=weight, linespacing=1.4)


def box(x, y, width, height, label, fill="white", edge=INK, size=12, dashed=False):
    axes.add_patch(FancyBboxPatch((x, y), width, height,
                   boxstyle="round,pad=0,rounding_size=0.09", linewidth=1.1,
                   facecolor=fill, edgecolor=edge, linestyle="--" if dashed else "-"))
    text(x + width / 2, y + height / 2, label, size)


def arrow(points, color=INK, dashed=False):
    for start, end in zip(points[:-2], points[1:-1]):
        axes.plot([start[0], end[0]], [start[1], end[1]], color=color,
                  linewidth=1.1, linestyle="--" if dashed else "-", zorder=2)
    axes.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                   mutation_scale=11, linewidth=1.1, color=color,
                   linestyle="--" if dashed else "-", shrinkA=0, shrinkB=2))


for panel_x, panel_width, panel_color, title in [
    (0.05, 4.25, BLUE, "(a) Task-conditioned inputs"),
    (4.65, 4.9, GREEN, "(b) Set utility"),
    (9.9, 8.05, ORANGE, "(c) Cost-aware team construction"),
]:
    axes.add_patch(FancyBboxPatch((panel_x, 0.52), panel_width, 5.32,
                   boxstyle="round,pad=0,rounding_size=0.12",
                   edgecolor="#D6DEE5", facecolor="#FAFBFC", linewidth=0.8, zorder=0))
    text(panel_x + 0.18, 5.53, title, 14, panel_color, "bold", "left")

box(0.32, 4.16, 3.71, 0.91,
    "MLP compatibility scores\n" + r"$\hat{\mathbf{s}}_t=[\hat{s}_{t,1},\ldots,\hat{s}_{t,A}]$",
    "#EAF2F8", BLUE)
box(0.32, 2.57, 3.71, 1.12,
    "Center & normalize task profile\n" + r"$w_{t,m}=\mathrm{softmax}_m(\mu_m^\top\hat{z}_t/\tau)$",
    "#EAF2F8", BLUE)
arrow([(2.17, 4.16), (2.17, 3.69)])
box(0.32, 0.87, 3.71, 1.05,
    "Offline task-demand model\n" + r"Centers $\{\mu_m\}$  /  Coverage $Q=[q_{im}]$",
    "#F1F3F5", "#687784", dashed=True)
arrow([(2.17, 1.92), (2.17, 2.57)], dashed=True)

box(4.92, 4.16, 4.36, 0.91,
    "Maximum compatibility\n" + r"$F_1(S)=\max_{i\in S}\hat{s}_{t,i}$",
    "#EAF5F0", GREEN)
box(4.92, 2.57, 4.36, 1.12,
    "Soft demand coverage\n" + r"$F_2(S)=\sum_m w_{t,m}[1-\prod_{i\in S}(1-q_{im})]$",
    "#EAF5F0", GREEN, size=11.5)
arrow([(4.03, 4.61), (4.92, 4.61)], BLUE)
arrow([(4.03, 3.13), (4.92, 3.13)], BLUE)
arrow([(4.03, 1.39), (4.49, 1.39), (4.49, 2.79), (4.92, 2.79)], dashed=True)
box(4.92, 0.87, 4.36, 1.05,
    "Combined utility\n" + r"$F(S)=(1-\lambda)F_1(S)+\lambda F_2(S)$",
    "#EAF5F0", GREEN)
arrow([(9.28, 4.61), (9.42, 4.61), (9.42, 2.14), (7.9, 2.14), (7.9, 1.92)], GREEN)
arrow([(6.3, 2.57), (6.3, 1.92)], GREEN)

box(10.18, 4.16, 3.03, 0.91,
    "Seed with a feasible agent\n" + r"$i_0=\arg\max_i\;\hat{s}_{t,i}/c_i$",
    "#FBF2E5", ORANGE, size=11.5)
box(14.0, 4.16, 3.66, 0.91,
    "Filter remaining agents\nBudget + compatibility floor",
    "#FBF2E5", ORANGE, size=11.5)
arrow([(13.21, 4.61), (14, 4.61)])
box(14.0, 2.57, 3.66, 1.12,
    "Select by marginal gain / cost\n" + r"$i^*=\arg\max_{i\in R(S)}\;\Delta(i\mid S)/c_i$",
    "#FBF2E5", ORANGE, size=11.5)
arrow([(15.83, 4.16), (15.83, 3.69)])
box(10.18, 2.57, 3.03, 1.12,
    "Accept & update\n" + r"$S\leftarrow S\cup\{i^*\}$" + "\nRefresh cost and coverage",
    "#FBF2E5", ORANGE, size=11.5)
arrow([(14, 3.13), (13.21, 3.13)])
arrow([(11.7, 3.69), (11.7, 3.94), (13.6, 3.94), (13.6, 4.61), (14, 4.61)])
text(12.72, 3.79, "continue", 10, ORANGE)
arrow([(9.28, 1.39), (9.72, 1.39), (9.72, 2.32), (15.83, 2.32), (15.83, 2.57)], GREEN)
text(13.9, 2.13, r"$\Delta(i\mid S)=F(S\cup\{i\})-F(S)$", 11, GREEN)

box(10.18, 0.87, 3.03, 1.05,
    "Stopping rules\nSize / target reached; no candidate;\ninsufficient additional gain",
    "white", "#687784", size=10.5)
box(14.0, 0.87, 3.66, 1.05,
    "Selected agent set  $S$\nReady for multi-agent collaboration",
    "#EEEFF8", "#5C608C", size=11.5)
arrow([(11.7, 2.57), (11.7, 1.92)])
arrow([(13.21, 1.39), (14, 1.39)])
text(13.59, 1.65, "stop", 10)
text(0.12, 0.19,
     r"$R(S)$: unselected agents within budget with $\hat{s}_{t,i}\geq\max(0.30,\rho F_1(S))$."
     "   Dashed: offline model.   Compatibility scores are not success probabilities.",
     10.5, "#52616D", ha="left")

for extension in ("svg", "pdf", "png"):
    figure.savefig(OUTPUT / f"agent_selection_paper.{extension}", dpi=300,
                   facecolor="white")
plt.close(figure)
