#!/usr/bin/env python3
"""Run hot-expert prefetch accuracy cases on WikiText-103 and plot heatmaps.

By default this script produces six PNG files:

  - fp16 decode precision / decode recall / prefill precision
  - quantized decode precision / decode recall / prefill precision

The plots are written into a PNG folder along with raw benchmark JSON files.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from plot_hot_prefetch_stats import plot_heatmap


def read_prompt_lines(path):
    with open(path, "r", encoding="utf-8") as fin:
        return [line.strip() for line in fin if line.strip()]


def load_wikitext103_texts(cache_dir, split, local_files_only):
    try:
        from datasets import DownloadConfig, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "datasets is not installed. Install it, or pass --data-file with "
            "newline-delimited WikiText-103 prompts/texts."
        ) from exc

    download_config = DownloadConfig(local_files_only=local_files_only)
    ds = load_dataset(
        "wikitext",
        "wikitext-103-raw-v1",
        split=split,
        cache_dir=cache_dir,
        download_config=download_config,
    )
    return [row["text"].strip() for row in ds if row.get("text", "").strip()]


def sample_prompts(texts, num_prompts, seed):
    rng = random.Random(seed)
    if not texts:
        raise RuntimeError("no source texts available for prompt sampling")
    if len(texts) >= num_prompts:
        return rng.sample(texts, num_prompts)
    return [rng.choice(texts) for _ in range(num_prompts)]


def write_prompt_file(prompts, path):
    with open(path, "w", encoding="utf-8") as fout:
        for prompt in prompts:
            fout.write(prompt.replace("\n", "\\n") + "\n")


def extract_benchmark_json(output):
    for line in output.splitlines():
        if line.startswith("BENCHMARK_JSON "):
            return json.loads(line[len("BENCHMARK_JSON "):])
    return None


def build_command(args, prompt_file, compress_weight):
    cmd = [
        args.python,
        "-m",
        "flexllmgen.mixtral_new",
        "--prompt-file",
        str(prompt_file),
        "--prompt-len",
        str(args.prompt_len),
        "--gen-len",
        str(args.gen_len),
        "--gpu-batch-size",
        str(args.gpu_batch_size),
        "--num-gpu-batches",
        str(args.num_gpu_batches),
        "--percent",
        *[str(x) for x in args.percent],
        "--multi-batch-shared-experts",
        "true",
        "--hot-expert-prefetch",
        "--expert-correlation-input",
        args.expert_correlation_input,
        "--hot-expert-k",
        str(args.hot_expert_k),
        "--print-benchmark-json",
    ]
    if args.adjust_expert_order:
        cmd.append("--adjust-expert-order")
    if args.zigzag_block_schedule:
        cmd.append("--zigzag-block-schedule")
    if compress_weight:
        cmd.append("--compress-weight")
    return cmd


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fout:
        json.dump(obj, fout, ensure_ascii=False, indent=2, sort_keys=True)
        fout.write("\n")


def run_case(args, prompt_file, out_dir, tag, compress_weight):
    raw_path = out_dir / f"{tag}_raw.log"
    json_path = out_dir / f"{tag}_benchmark.json"

    if args.resume and json_path.exists():
        with open(json_path, "r", encoding="utf-8") as fin:
            bench = json.load(fin)
        print(f"SKIP existing {json_path}")
        return bench

    cmd = build_command(args, prompt_file, compress_weight)
    print("RUN:", " ".join(cmd), flush=True)
    if args.dry_run:
        return None

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    raw_path.write_text(proc.stdout, encoding="utf-8")
    bench = extract_benchmark_json(proc.stdout)
    if proc.returncode != 0 or bench is None:
        failure = {
            "returncode": proc.returncode,
            "error": proc.stdout[-4000:],
            "cmd": cmd,
        }
        write_json(json_path, failure)
        raise RuntimeError(
            f"{tag} failed rc={proc.returncode}; see {raw_path} and {json_path}"
        )

    write_json(json_path, bench)
    print(f"Wrote {json_path}")
    return bench


def plot_case(args, out_dir, tag, bench):
    metrics = [
        ("decode", "precision"),
        ("decode", "recall"),
        ("prefill", "precision"),
    ]
    if args.include_prefill_recall:
        metrics.append(("prefill", "recall"))

    for phase, metric in metrics:
        output = out_dir / (
            f"hot_prefetch_{tag}_{phase}_{metric}"
            f"_bs{args.gpu_batch_size}_n{args.num_gpu_batches}.png"
        )
        plot_heatmap(bench, phase, metric, output, args.annotate)
        print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-batch-size", type=int, default=4)
    parser.add_argument("--num-gpu-batches", type=int, default=4)
    parser.add_argument("--percent", nargs=6, type=int, default=[0, 40, 100, 0, 100, 0])
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--gen-len", type=int, default=8)
    parser.add_argument("--data-file", type=str)
    parser.add_argument("--dataset-cache-dir", default="/root/autodl-tmp/hf_cache/datasets")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="png/hot_prefetch_wikitext103_bs4_n4")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--expert-correlation-input", default="expert_corr_mixtral8x7b_wikitext2.json")
    parser.add_argument("--hot-expert-k", type=int, default=2)
    parser.add_argument("--adjust-expert-order", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zigzag-block-schedule", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--annotate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-prefill-recall", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_batch = args.gpu_batch_size * args.num_gpu_batches
    if args.data_file:
        texts = read_prompt_lines(args.data_file)
    else:
        texts = load_wikitext103_texts(
            args.dataset_cache_dir, args.dataset_split, args.local_files_only
        )
    prompts = sample_prompts(texts, total_batch, args.seed)

    prompt_dir = Path(tempfile.mkdtemp(prefix="mixtral_hot_prefetch_wt103_"))
    prompt_file = prompt_dir / "prompts.txt"
    write_prompt_file(prompts, prompt_file)
    print(f"Prompt file: {prompt_file}")

    cases = [
        ("fp16", False),
        ("quantized", True),
    ]
    for tag, compress_weight in cases:
        bench = run_case(args, prompt_file, out_dir, tag, compress_weight)
        if bench is not None:
            plot_case(args, out_dir, tag, bench)

    print(f"Done. PNG files are in {out_dir}")


if __name__ == "__main__":
    main()
