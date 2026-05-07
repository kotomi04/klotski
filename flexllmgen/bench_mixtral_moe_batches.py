"""MoE prefill/decode batch sweep for mixtral_new.py.

Run from the repository root:

    python3 -m flexllmgen.bench_mixtral_moe_batches \
      --model mistralai/Mixtral-8x7B-v0.1 \
      --path ~/mixtral_weights \
      --prompt "Question: What is the capital of France? Answer:" \
      --prompt-len 64 \
      --gen-len 32 \
      --percent 0 100 100 0 100 0 \
      --batch-sizes 4 8 16 32 64 \
      --pin-weight false \
      --multi-batch-shared-experts false \
      --output mixtral_moe_batch_sweep.csv
"""

import argparse
import csv
import json
import subprocess
import sys
import time


DEFAULT_BATCH_SIZES = [4, 8, 16, 32, 64]


def validate_percent(values):
    if len(values) != 6:
        raise ValueError("--percent must contain exactly six numbers")
    if values[0] + values[1] > 100:
        raise ValueError("weight gpu+cpu percent cannot exceed 100")
    if values[2] + values[3] > 100:
        raise ValueError("cache gpu+cpu percent cannot exceed 100")
    if values[4] + values[5] > 100:
        raise ValueError("activation gpu+cpu percent cannot exceed 100")
    return values


def parse_benchmark_json(stdout):
    for line in reversed(stdout.splitlines()):
        if line.startswith("BENCHMARK_JSON "):
            return json.loads(line[len("BENCHMARK_JSON "):])
    return {}


def run_case(args, batch_size):
    cmd = [
        sys.executable,
        "-m",
        args.module,
        "--model",
        args.model,
        "--path",
        args.path,
        "--offload-dir",
        args.offload_dir,
        "--prompt",
        args.prompt,
        "--prompt-len",
        str(args.prompt_len),
        "--gen-len",
        str(args.gen_len),
        "--gpu-batch-size",
        str(batch_size),
        "--num-gpu-batches",
        str(args.num_gpu_batches),
        "--percent",
        *[str(x) for x in args.percent],
        "--pin-weight",
        str(args.pin_weight).lower(),
        "--multi-batch-shared-experts",
        str(args.multi_batch_shared_experts).lower(),
        "--print-benchmark-json",
    ]
    if args.cut_gen_len is not None:
        cmd.extend(["--cut-gen-len", str(args.cut_gen_len)])
    if args.compress_weight:
        cmd.append("--compress-weight")
    if args.compress_cache:
        cmd.append("--compress-cache")
    if args.hot_expert_prefetch:
        cmd.append("--hot-expert-prefetch")
    if args.expert_correlation_input:
        cmd.extend(["--expert-correlation-input", args.expert_correlation_input])
    if args.hot_expert_k is not None:
        cmd.extend(["--hot-expert-k", str(args.hot_expert_k)])
    if args.adjust_expert_order:
        cmd.append("--adjust-expert-order")

    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=args.repo_root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    process_latency = time.perf_counter() - start

    row = parse_benchmark_json(proc.stdout)
    row.update({
        "returncode": proc.returncode,
        "process_latency_s": process_latency,
        "stdout_tail": proc.stdout[-500:].replace("\n", "\\n"),
        "stderr_tail": proc.stderr[-1000:].replace("\n", "\\n"),
        "command": " ".join(cmd),
    })
    if "batch_size" not in row:
        row.update({
            "batch_size": batch_size,
            "gpu_batch_size": batch_size,
            "num_gpu_batches": args.num_gpu_batches,
            "prompt_len": args.prompt_len,
            "gen_len": args.gen_len,
            "weight_gpu_percent": args.percent[0],
            "weight_cpu_percent": args.percent[1],
            "weight_disk_percent": 100 - args.percent[0] - args.percent[1],
            "cache_gpu_percent": args.percent[2],
            "cache_cpu_percent": args.percent[3],
            "cache_disk_percent": 100 - args.percent[2] - args.percent[3],
            "activation_gpu_percent": args.percent[4],
            "activation_cpu_percent": args.percent[5],
            "activation_disk_percent": 100 - args.percent[4] - args.percent[5],
            "compress_weight": args.compress_weight,
            "compress_cache": args.compress_cache,
            "pin_weight": args.pin_weight,
            "multi_batch_shared_experts": args.multi_batch_shared_experts,
            "hot_expert_prefetch": args.hot_expert_prefetch,
            "adjust_expert_order": args.adjust_expert_order,
        })
    return row


def write_csv(path, rows):
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(path, "w", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/home/xhz/FlexLLMGen")
    parser.add_argument("--module", default="flexllmgen.mixtral_new")
    parser.add_argument("--model", default="mistralai/Mixtral-8x7B-v0.1")
    parser.add_argument("--path", default="~/mixtral_weights")
    parser.add_argument("--offload-dir", default="~/mixtral_offload_dir")
    parser.add_argument("--prompt", default="Question: What is the capital of France? Answer:")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--gen-len", type=int, default=32)
    parser.add_argument("--cut-gen-len", type=int)
    parser.add_argument("--num-gpu-batches", type=int, default=1)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--percent", nargs="+", type=int,
                        default=[0, 100, 100, 0, 100, 0])
    parser.add_argument("--pin-weight", type=lambda x: x.lower() in ("1", "true", "yes"),
                        default=False)
    parser.add_argument("--multi-batch-shared-experts",
                        type=lambda x: x.lower() in ("1", "true", "yes"),
                        default=False)
    parser.add_argument("--hot-expert-prefetch", action="store_true")
    parser.add_argument("--expert-correlation-input")
    parser.add_argument("--hot-expert-k", type=int)
    parser.add_argument("--adjust-expert-order", action="store_true")
    parser.add_argument("--compress-weight", action="store_true")
    parser.add_argument("--compress-cache", action="store_true")
    parser.add_argument("--output", default="mixtral_moe_batch_sweep.csv")
    args = parser.parse_args()
    args.percent = validate_percent(args.percent)

    rows = []
    for batch_size in args.batch_sizes:
        print(f"Running batch_size={batch_size} ...", flush=True)
        row = run_case(args, batch_size)
        rows.append(row)
        status = "ok" if row["returncode"] == 0 else "failed"
        print(
            f"{status}: bs={batch_size}, "
            f"prefill={float(row.get('prefill_tok_s', 0.0)):.4f} tok/s, "
            f"decode={float(row.get('decode_tok_s', 0.0)):.4f} tok/s, "
            f"total={float(row.get('generate_model_tok_s', 0.0)):.4f} tok/s, "
            f"process={row['process_latency_s']:.2f}s",
            flush=True,
        )
        if row["returncode"] != 0:
            print(row["stderr_tail"], flush=True)

    if rows:
        write_csv(args.output, rows)
        print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
