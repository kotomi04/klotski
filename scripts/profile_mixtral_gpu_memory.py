#!/usr/bin/env python3
"""Profile GPU memory while running one Mixtral inference command.

This script runs a full optimized Mixtral configuration and samples nvidia-smi
periodically. It writes:

  - a CSV timeline of GPU memory/utilization
  - a PNG plot showing memory over time
  - raw model stdout
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt


def read_prompt_lines(path):
    with open(path, "r", encoding="utf-8") as fin:
        return [line.strip() for line in fin if line.strip()]


def load_wikitext103_texts(cache_dir, split, local_files_only):
    try:
        from datasets import DownloadConfig, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "datasets is not installed. Install it, or pass --data-file."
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
    if len(texts) >= num_prompts:
        return rng.sample(texts, num_prompts)
    return [rng.choice(texts) for _ in range(num_prompts)]


def write_prompt_file(prompts, path):
    with open(path, "w", encoding="utf-8") as fout:
        for prompt in prompts:
            fout.write(prompt.replace("\n", "\\n") + "\n")


def query_gpu():
    cmd = [
        "nvidia-smi",
        "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    parts = [x.strip() for x in out.split(",")]
    return {
        "timestamp": parts[0],
        "memory_used_mib": float(parts[1]),
        "memory_total_mib": float(parts[2]),
        "gpu_util_percent": float(parts[3]),
        "power_w": float(parts[4]) if parts[4] != "[Not Supported]" else 0.0,
    }


def query_process_memory(pid):
    cmd = [
        "nvidia-smi",
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True).strip()
    except subprocess.CalledProcessError:
        return 0.0
    total = 0.0
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2 and parts[0] == str(pid):
            total += float(parts[1])
    return total


def extract_benchmark_json(output):
    for line in output.splitlines():
        if line.startswith("BENCHMARK_JSON "):
            return json.loads(line[len("BENCHMARK_JSON "):])
    return None


def build_command(args, prompt_file):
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
        "--adjust-expert-order",
        "--zigzag-block-schedule",
        "--compress-weight",
        "--print-benchmark-json",
    ]
    return cmd


def write_csv(path, rows):
    fields = [
        "elapsed_s",
        "timestamp",
        "memory_used_mib",
        "memory_total_mib",
        "process_memory_mib",
        "gpu_util_percent",
        "power_w",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_profile(path, rows, title):
    t = [r["elapsed_s"] for r in rows]
    mem = [r["memory_used_mib"] / 1024.0 for r in rows]
    proc_mem = [r["process_memory_mib"] / 1024.0 for r in rows]
    util = [r["gpu_util_percent"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax1.plot(t, mem, label="GPU memory used", linewidth=2.0, color="#2563eb")
    if any(x > 0 for x in proc_mem):
        ax1.plot(t, proc_mem, label="Mixtral process memory", linewidth=1.8, color="#16a34a")
    ax1.set_xlabel("Elapsed time (s)")
    ax1.set_ylabel("Memory (GiB)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    peak = max(mem) if mem else 0
    if t:
        peak_idx = mem.index(max(mem))
        ax1.scatter([t[peak_idx]], [peak], color="#dc2626", zorder=4)
        ax1.annotate(
            f"peak {peak:.2f} GiB",
            xy=(t[peak_idx], peak),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
            color="#dc2626",
        )

    ax2 = ax1.twinx()
    ax2.plot(t, util, label="GPU util", linewidth=1.2, color="#f97316", alpha=0.75)
    ax2.set_ylabel("GPU utilization (%)")
    ax2.set_ylim(0, 105)

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right")
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-batch-size", type=int, default=16)
    parser.add_argument("--num-gpu-batches", type=int, default=4)
    parser.add_argument("--percent", nargs=6, type=int, default=[0, 60, 100, 0, 100, 0])
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--gen-len", type=int, default=8)
    parser.add_argument("--data-file")
    parser.add_argument("--dataset-cache-dir", default="/root/autodl-tmp/hf_cache/datasets")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-interval", type=float, default=0.5)
    parser.add_argument("--out-dir", default="png/gpu_memory_profile_full")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--expert-correlation-input", default="expert_corr_mixtral8x7b_wikitext2.json")
    parser.add_argument("--hot-expert-k", type=int, default=2)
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
    prompt_dir = Path(tempfile.mkdtemp(prefix="mixtral_gpu_mem_profile_"))
    prompt_file = prompt_dir / "prompts.txt"
    write_prompt_file(prompts, prompt_file)

    cmd = build_command(args, prompt_file)
    print("RUN:", " ".join(cmd), flush=True)

    raw_log_path = out_dir / "mixtral_stdout.log"
    raw_log = open(raw_log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=raw_log,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    rows = []
    start = time.time()
    try:
        while proc.poll() is None:
            now = time.time()
            try:
                row = query_gpu()
                row["elapsed_s"] = now - start
                row["process_memory_mib"] = query_process_memory(proc.pid)
                rows.append(row)
            except Exception as exc:
                print(f"sample failed: {exc}", flush=True)
            time.sleep(args.sample_interval)
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise
    finally:
        raw_log.flush()
        raw_log.close()

    end = time.time()
    try:
        row = query_gpu()
        row["elapsed_s"] = end - start
        row["process_memory_mib"] = query_process_memory(proc.pid)
        rows.append(row)
    except Exception:
        pass

    raw_output = raw_log_path.read_text(encoding="utf-8", errors="replace")
    bench = extract_benchmark_json(raw_output)
    if bench:
        with open(out_dir / "benchmark.json", "w", encoding="utf-8") as fout:
            json.dump(bench, fout, ensure_ascii=False, indent=2, sort_keys=True)
            fout.write("\n")

    csv_path = out_dir / "gpu_memory_timeline.csv"
    png_path = out_dir / "gpu_memory_timeline.png"
    write_csv(csv_path, rows)
    title = (
        "Mixtral full-optimization GPU memory profile "
        f"(bs={args.gpu_batch_size}, n={args.num_gpu_batches}, "
        f"prompt={args.prompt_len}, gen={args.gen_len})"
    )
    plot_profile(png_path, rows, title)

    peak_mib = max((r["memory_used_mib"] for r in rows), default=0.0)
    peak_proc_mib = max((r["process_memory_mib"] for r in rows), default=0.0)
    print(f"Wrote {csv_path}")
    print(f"Wrote {png_path}")
    print(f"Peak GPU memory: {peak_mib / 1024.0:.2f} GiB")
    if peak_proc_mib > 0:
        print(f"Peak process GPU memory: {peak_proc_mib / 1024.0:.2f} GiB")
    print(f"Return code: {proc.returncode}")
    if proc.returncode != 0:
        print(raw_output[-2000:])
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
