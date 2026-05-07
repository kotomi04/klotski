"""Plot expert correlation tables collected by mixtral_new.py."""

import argparse
import json
import os

import numpy as np


def load_matrix(path, layer):
    with open(os.path.abspath(os.path.expanduser(path))) as fin:
        payload = json.load(fin)
    table = payload["corr"][str(layer)]
    num_experts = payload["metadata"]["num_experts"]
    mat = np.zeros((num_experts, num_experts), dtype=np.int64)
    for src, row in table.items():
        for dst, count in row.items():
            mat[int(src), int(dst)] = int(count)
    return payload, mat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--source-expert", type=int)
    parser.add_argument("--output", default="expert_correlation.png")
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting") from exc

    payload, mat = load_matrix(args.input, args.layer)
    num_experts = payload["metadata"]["num_experts"]

    if args.source_expert is None:
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(mat, cmap="Oranges")
        ax.set_title(f"Layer {args.layer} -> {args.layer + 1} expert correlation")
        ax.set_xlabel(f"Layer {args.layer + 1} expert")
        ax.set_ylabel(f"Layer {args.layer} expert")
        ax.set_xticks(range(num_experts))
        ax.set_yticks(range(num_experts))
        for src in range(num_experts):
            for dst in range(num_experts):
                ax.text(dst, src, str(mat[src, dst]), ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax)
    else:
        scores = mat[args.source_expert]
        hot = set(np.argsort(scores)[::-1][:args.top_k].tolist())
        colors = ["#f2c6a8" if i in hot else "#d9d9d9" for i in range(num_experts)]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(range(num_experts), scores, color=colors)
        ax.set_title(
            f"Layer {args.layer} expert {args.source_expert} -> layer {args.layer + 1}")
        ax.set_xlabel(f"Layer {args.layer + 1} expert")
        ax.set_ylabel("Historical selected frequency")
        ax.set_xticks(range(num_experts))
        for i, value in enumerate(scores):
            ax.text(i, value, str(int(value)), ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.abspath(os.path.expanduser(args.output)), dpi=200)
    print(args.output)


if __name__ == "__main__":
    main()
