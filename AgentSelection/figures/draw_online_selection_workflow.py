from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUTPUT_DIR = Path(__file__).resolve().parent


def add_box(ax, x, y, width, height, text, color, edge="#35526B", dashed=False):
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=color,
        edgecolor=edge,
        linewidth=1.5,
        linestyle="--" if dashed else "-",
    )
    ax.add_patch(box)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=10,
        color="#172B3A",
        linespacing=1.25,
    )
    return box


def add_arrow(ax, start, end, dashed=False):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.35,
        color="#496779",
        linestyle="--" if dashed else "-",
        connectionstyle="arc3,rad=0",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)


def center_right(box):
    return box.get_x() + box.get_width(), box.get_y() + box.get_height() / 2


def center_left(box):
    return box.get_x(), box.get_y() + box.get_height() / 2


def top_center(box):
    return box.get_x() + box.get_width() / 2, box.get_y() + box.get_height()


def bottom_center(box):
    return box.get_x() + box.get_width() / 2, box.get_y()


def main():
    fig, ax = plt.subplots(figsize=(20, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    online = "#EAF4FB"
    utility = "#EAF7EF"
    decision = "#FFF3D9"
    output = "#F3ECFA"
    offline = "#F2F3F5"

    input_box = add_box(
        ax,
        0.015,
        0.42,
        0.095,
        0.19,
        "New Task\n+\nCandidate Agent Pool",
        online,
    )
    mlp_box = add_box(
        ax,
        0.135,
        0.42,
        0.105,
        0.19,
        "MLP Compatibility\nPredictor",
        online,
    )
    scores_box = add_box(
        ax,
        0.265,
        0.42,
        0.105,
        0.19,
        "Compatibility Scores\n$\\{p_i\\}$",
        online,
    )

    f1_box = add_box(
        ax,
        0.405,
        0.68,
        0.105,
        0.16,
        "Reliability Utility\n$F_1(S)$",
        utility,
    )
    profile_box = add_box(
        ax,
        0.405,
        0.37,
        0.105,
        0.16,
        "Task Compatibility\nProfile",
        online,
    )
    weights_box = add_box(
        ax,
        0.545,
        0.37,
        0.105,
        0.16,
        "Task-Demand Weights\n$\\{w_m\\}$",
        utility,
    )
    capability_box = add_box(
        ax,
        0.405,
        0.075,
        0.245,
        0.16,
        "Offline Capability Model\nCluster Centers $\\{\\mu_m\\}$ and Coverage $\\{q_{im}\\}$",
        offline,
        dashed=True,
    )
    f2_box = add_box(
        ax,
        0.685,
        0.37,
        0.105,
        0.16,
        "Coverage Utility\n$F_2(S)$",
        utility,
    )

    combined_box = add_box(
        ax,
        0.555,
        0.68,
        0.19,
        0.16,
        "Combined Utility\n$F(S)=(1-\\lambda)F_1(S)+\\lambda F_2(S)$",
        utility,
    )
    greedy_box = add_box(
        ax,
        0.78,
        0.68,
        0.105,
        0.16,
        "Greedy Marginal-\nGain Selection",
        decision,
    )
    selected_box = add_box(
        ax,
        0.91,
        0.68,
        0.075,
        0.16,
        "Selected\nAgents",
        output,
    )
    collaboration_box = add_box(
        ax,
        0.78,
        0.37,
        0.105,
        0.16,
        "Multi-Agent\nCollaboration",
        output,
    )
    response_box = add_box(
        ax,
        0.91,
        0.37,
        0.075,
        0.16,
        "Final\nResponse",
        output,
    )
    constraints_box = add_box(
        ax,
        0.78,
        0.075,
        0.205,
        0.16,
        "Selection Constraints\nTeam Size / Budget / Minimum Gain",
        offline,
        dashed=True,
    )

    add_arrow(ax, center_right(input_box), center_left(mlp_box))
    add_arrow(ax, center_right(mlp_box), center_left(scores_box))
    add_arrow(ax, center_right(scores_box), center_left(profile_box))
    add_arrow(ax, (0.335, 0.61), center_left(f1_box))
    add_arrow(ax, center_right(profile_box), center_left(weights_box))
    add_arrow(ax, center_right(weights_box), center_left(f2_box))
    add_arrow(ax, top_center(capability_box), bottom_center(weights_box), dashed=True)
    add_arrow(ax, (0.65, 0.155), bottom_center(f2_box), dashed=True)
    add_arrow(ax, center_right(f1_box), center_left(combined_box))
    add_arrow(ax, top_center(f2_box), (0.70, 0.68))
    add_arrow(ax, center_right(combined_box), center_left(greedy_box))
    add_arrow(ax, center_right(greedy_box), center_left(selected_box))
    add_arrow(ax, bottom_center(selected_box), top_center(collaboration_box))
    add_arrow(ax, center_right(collaboration_box), center_left(response_box))
    add_arrow(ax, top_center(constraints_box), bottom_center(greedy_box), dashed=True)

    ax.text(
        0.015,
        0.93,
        "Online Agent Selection and Multi-Agent Collaboration Workflow",
        fontsize=17,
        fontweight="bold",
        color="#183447",
    )
    ax.text(
        0.015,
        0.885,
        "Solid arrows: online inference    Dashed arrows/boxes: offline learned information or constraints",
        fontsize=9.5,
        color="#5E7180",
    )

    fig.tight_layout(pad=0.6)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(
            OUTPUT_DIR / f"online_agent_selection_workflow.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
