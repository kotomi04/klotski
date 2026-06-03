#!/usr/bin/env python3
"""Run klotski Mixtral MoE experiments and collect throughput metrics.

Produces a CSV `experiment_results.csv` in the current working directory.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path


def sample_prompts(data_file, num_prompts):
    with open(data_file, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    if not lines:
        raise RuntimeError(f"no prompts found in {data_file}")
    if len(lines) >= num_prompts:
        return random.sample(lines, num_prompts)
    # if not enough, sample with replacement
    return [random.choice(lines) for _ in range(num_prompts)]


def write_prompt_file(prompts, path):
    with open(path, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write(p.replace("\n", "\\n") + "\n")


def run_one(cmd, cwd=None):
    print("RUN:", " ".join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd)
    return proc.returncode, proc.stdout


def extract_benchmark_json(output):
    for line in output.splitlines():
        if line.startswith("BENCHMARK_JSON "):
            try:
                return json.loads(line[len("BENCHMARK_JSON "):])
            except Exception:
                continue
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-file", type=str, default="wikitext2_corr_prompts.txt",
                        help="newline-delimited text prompts (one per line)")
    parser.add_argument("--out-csv", type=str, default="experiment_results.csv")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--hot-expert-k", type=int, default=2)
    args = parser.parse_args()

    gpu_batch_sizes = [4, 8, 16, 32, 64]
    num_gpu_batches_list = [4, 6, 8, 10, 12]
    percent = [0, 0, 100, 0, 100, 0]
    prompt_len = 512
    gen_len = 32

    # compute max prompts needed
    max_prompts = max([g * n for g in gpu_batch_sizes for n in num_gpu_batches_list])

    data_file = Path(args.data_file)
    if not data_file.exists():
        raise SystemExit(f"data file not found: {data_file}")

    prompts = sample_prompts(str(data_file), max_prompts)
    tmpdir = tempfile.mkdtemp(prefix="klotski_prompts_")
    prompt_file = os.path.join(tmpdir, "prompts.txt")
    write_prompt_file(prompts, prompt_file)

    results = []

    base_cmd_prefix = [args.python, "-m", "flexllmgen.mixtral_new", "--prompt-file", prompt_file,
                       "--prompt-len", str(prompt_len), "--gen-len", str(gen_len),
                       "--print-benchmark-json", "--hot-expert-k", str(args.hot_expert_k)]

    # baseline sweep
    for gbs in gpu_batch_sizes:
        for ngg in num_gpu_batches_list:
            cmd = list(base_cmd_prefix) + ["--gpu-batch-size", str(gbs), "--num-gpu-batches", str(ngg),
                                           "--percent"] + [str(x) for x in percent]
            code, out = run_one(cmd)
            bench = extract_benchmark_json(out)
            if bench is None:
                print("WARNING: no BENCHMARK_JSON found for", gbs, ngg)
            bench = bench or {}
            bench.update({"gpu_batch_size": gbs, "num_gpu_batches": ngg})
            results.append(bench)

    # compressed + hot-prefetch + adjust-expert-order run (batch=4, n=4)
    cmd = list(base_cmd_prefix) + ["--gpu-batch-size", "4", "--num-gpu-batches", "4",
                                   "--percent"] + [str(x) for x in percent]
    cmd += ["--compress-weight", "--hot-expert-prefetch", "--adjust-expert-order"]
    code, out = run_one(cmd)
    bench = extract_benchmark_json(out) or {}
    bench.update({"gpu_batch_size": 4, "num_gpu_batches": 4, "compressed_prefetch": True})
    results.append(bench)

    # write CSV
    import csv
    keys = [
        "gpu_batch_size", "num_gpu_batches", "batch_size", "prompt_len", "gen_len",
        "method", "generate_model_tok_s", "generate_total_s", "prefill_total_s", "decode_total_s"
    ]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=keys)
        writer.writeheader()
        for r in results:
            row = {k: r.get(k, "") for k in keys}
            writer.writerow(row)

    print(f"Wrote results to {args.out_csv}")


if __name__ == "__main__":
    main()
