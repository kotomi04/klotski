import argparse
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np


def load_benchmark_json(path):
    with open(os.path.abspath(os.path.expanduser(path))) as fin:
        text = fin.read()

    marker = "BENCHMARK_JSON "
    if marker in text:
        text = text.split(marker, 1)[1]

    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"BENCHMARK_JSON\s+({.*})", text, re.S)
        if not match:
            raise
        return json.loads(match.group(1))


def build_matrix(stats, phase, metric, num_layers, num_experts):
    matrix = np.full((num_layers, num_experts), np.nan, dtype=float)
    phase_stats = stats.get("hot_prefetch_layer_expert_stats", {}).get(phase, {})
    for layer_id, layer_stats in phase_stats.items():
        layer_id = int(layer_id)
        if layer_id < 0 or layer_id >= num_layers:
            continue
        for expert_id, expert_stats in layer_stats.items():
            expert_id = int(expert_id)
            if expert_id < 0 or expert_id >= num_experts:
                continue
            matrix[layer_id, expert_id] = float(expert_stats.get(metric, 0.0))
    return matrix


def annotate(ax, matrix, fmt):
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            if np.isnan(value):
                continue
            ax.text(col, row, format(value, fmt),
                    ha="center", va="center", fontsize=6, color="black")


def plot_heatmap(stats, phase, metric, output, annotate_values):
    num_layers = int(stats.get("num_moe_layers", 32))
    num_experts = 8
    layer_stats = stats.get("hot_prefetch_layer_expert_stats", {}).get(phase, {})
    for layer in layer_stats.values():
        if layer:
            num_experts = max(num_experts, max(int(x) for x in layer) + 1)

    matrix = build_matrix(stats, phase, metric, num_layers, num_experts)
    masked = np.ma.masked_invalid(matrix)

    fig_h = max(7, num_layers * 0.28)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    cmap = "viridis" if metric in ("precision", "recall") else "magma"
    im = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap)

    ax.set_title(f"{phase} hot expert prefetch {metric}")
    ax.set_xlabel("Expert id")
    ax.set_ylabel("MoE layer id")
    ax.set_xticks(np.arange(num_experts))
    ax.set_yticks(np.arange(num_layers))
    ax.set_xticklabels([str(i) for i in range(num_experts)])
    ax.set_yticklabels([str(i) for i in range(num_layers)])

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(metric)

    if annotate_values:
        annotate(ax, matrix, ".2f" if metric in ("precision", "recall") else ".0f")

    fig.tight_layout()
    fig.savefig(os.path.abspath(os.path.expanduser(output)), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="File containing raw JSON or a BENCHMARK_JSON line")
    parser.add_argument("--phase", choices=["prefill", "decode"], default="decode")
    parser.add_argument(
        "--metric",
        choices=["precision", "recall", "hit", "predicted", "used"],
        default="precision",
    )
    parser.add_argument("--output", default="hot_prefetch_heatmap.png")
    parser.add_argument("--annotate", action="store_true")
    args = parser.parse_args()

    stats = load_benchmark_json(args.input)
    plot_heatmap(stats, args.phase, args.metric, args.output, args.annotate)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
