"""Plot recorded silhouette scores from trusted local capability models.

Run from the repository root:
    python -m AgentSelection.figures.draw_m_silhouette
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from AgentSelection.coverage import CapabilityCoverageModel


ROOT = Path(__file__).resolve().parents[2]
DATASETS = (
    ("MMLU", "mmlu", "#2563A6"),
    ("MMLU-Pro", "mmlupro", "#17816B"),
    ("GSM8K", "gsm8k", "#B86725"),
    ("HumanEval", "humaneval", "#965080"),
)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), sharey=True,
                             constrained_layout=True)
    for index, (ax, (name, key, color)) in enumerate(zip(axes.flat, DATASETS)):
        model = CapabilityCoverageModel.load(
            ROOT / "models" / "agent_selection" / f"capability_{key}.pkl"
        )
        scores = model.silhouette_scores
        if not scores or model.selected_k not in scores:
            raise ValueError(f"Missing recorded silhouette scores for {name}")
        ms = sorted(scores)
        values = [scores[m] for m in ms]
        selected_m = model.selected_k
        selected_score = scores[selected_m]
        ax.plot(ms, values, color=color, marker="o", markersize=4,
                linewidth=1.6)
        ax.axvline(selected_m, color=color, linestyle="--", linewidth=0.9,
                   alpha=0.5)
        ax.scatter([selected_m], [selected_score], marker="*", s=145,
                   color=color, edgecolor="black", linewidth=0.6, zorder=4)
        ax.annotate(f"Selected M = {selected_m}\nSilhouette = {selected_score:.4f}",
                    xy=(selected_m, selected_score), xytext=(8, 10),
                    textcoords="offset points", fontsize=9, color=color)
        ax.set_title(f"({chr(97 + index)}) {name}", loc="left", fontsize=11)
        ax.set_xlabel("Number of task-demand profiles ($M$)")
        ax.set_xticks(ms)
        ax.set_xlim(min(ms) - 0.6, max(ms) + 0.6)
        ax.set_ylim(0.30, 0.75)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        ax.set_axisbelow(True)
        if index % 2 == 0:
            ax.set_ylabel("Cosine silhouette score")
        print(f"{name}: selected M={selected_m}, silhouette={selected_score:.6f}")

    output = ROOT / "Picture"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = output / f"m_silhouette.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
