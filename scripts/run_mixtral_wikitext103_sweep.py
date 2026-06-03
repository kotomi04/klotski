#!/usr/bin/env python3
"""Run Mixtral throughput sweeps with WikiText-103 sampled prompts.

The reported throughput is generated output tokens divided by generation time,
where generation time is prefill_total_s + decode_total_s from BENCHMARK_JSON.
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path


DEFAULT_BATCH_SIZES = [4, 8, 16, 32, 64]
DEFAULT_NUM_GPU_BATCHES = [4, 6, 8, 10, 12]
DEFAULT_PERCENT = [0, 40, 100, 0, 100, 0]


def parse_int_list(value):
    if isinstance(value, list):
        return value
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def read_prompt_lines(path):
    with open(path, "r", encoding="utf-8") as fin:
        return [line.strip() for line in fin if line.strip()]


def load_wikitext103_texts(cache_dir, split, local_files_only):
    try:
        from datasets import DownloadConfig, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "datasets is not installed. Install it, or pass --data-file with "
            "newline-delimited WikiText-103 prompts/texts.") from exc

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


def completed_keys(jsonl_path):
    done = set()
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("returncode", 0) == 0:
                done.add((row.get("gpu_batch_size"), row.get("num_gpu_batches")))
    return done


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path, rows):
    fields = [
        "gpu_batch_size",
        "num_gpu_batches",
        "total_batch_size",
        "prompt_len",
        "gen_len",
        "output_tokens",
        "generation_time_s",
        "output_tok_s",
        "prefill_tok_s",
        "decode_tok_s",
        "method",
        "returncode",
        "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def load_jsonl_rows(path):
    rows = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def build_run_command(args, prompt_file, gpu_batch_size, num_gpu_batches):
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
        str(gpu_batch_size),
        "--num-gpu-batches",
        str(num_gpu_batches),
        "--percent",
        *[str(x) for x in args.percent],
        "--multi-batch-shared-experts",
        "true",
        "--print-benchmark-json",
    ]
    if args.hot_expert_prefetch:
        cmd.append("--hot-expert-prefetch")
    if args.expert_correlation_input:
        cmd.extend(["--expert-correlation-input", args.expert_correlation_input])
    if args.hot_expert_k is not None:
        cmd.extend(["--hot-expert-k", str(args.hot_expert_k)])
    if args.adjust_expert_order:
        cmd.append("--adjust-expert-order")
    if args.zigzag_block_schedule:
        cmd.append("--zigzag-block-schedule")
    if args.compress_weight:
        cmd.append("--compress-weight")
    if args.compress_cache:
        cmd.append("--compress-cache")
    return cmd


def summarize_result(bench, returncode, stderr_tail, gpu_batch_size, num_gpu_batches, args):
    total_batch = gpu_batch_size * num_gpu_batches
    measured_gen_len = args.gen_len
    if bench:
        measured_gen_len = bench.get("measured_gen_len", args.gen_len)
    output_tokens = total_batch * measured_gen_len
    prefill_total = float(bench.get("prefill_total_s", 0.0)) if bench else 0.0
    decode_total = float(bench.get("decode_total_s", 0.0)) if bench else 0.0
    generation_time = prefill_total + decode_total
    output_tok_s = output_tokens / generation_time if generation_time > 0 else 0.0
    row = {
        "gpu_batch_size": gpu_batch_size,
        "num_gpu_batches": num_gpu_batches,
        "total_batch_size": total_batch,
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "output_tokens": output_tokens,
        "generation_time_s": generation_time,
        "output_tok_s": output_tok_s,
        "returncode": returncode,
        "error": "" if returncode == 0 else stderr_tail[-1000:],
    }
    if bench:
        row.update({
            "prefill_tok_s": bench.get("prefill_tok_s"),
            "decode_tok_s": bench.get("decode_tok_s"),
            "method": bench.get("method"),
            "benchmark": bench,
        })
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-batch-sizes", default=",".join(map(str, DEFAULT_BATCH_SIZES)))
    parser.add_argument("--num-gpu-batches-list", default=",".join(map(str, DEFAULT_NUM_GPU_BATCHES)))
    parser.add_argument("--percent", nargs=6, type=int, default=DEFAULT_PERCENT)
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--gen-len", type=int, default=32)
    parser.add_argument("--data-file", type=str)
    parser.add_argument("--dataset-cache-dir", default="/root/autodl-tmp/hf_cache/datasets")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-csv", default="mixtral_wikitext103_sweep.csv")
    parser.add_argument("--out-jsonl", default="mixtral_wikitext103_sweep.jsonl")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-total-batch", type=int, default=0,
                        help="Skip cases with gpu_batch_size*num_gpu_batches above this value; 0 means no limit.")
    parser.add_argument("--hot-expert-prefetch", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--expert-correlation-input", type=str,
                        default="expert_corr_mixtral8x7b_wikitext2.json")
    parser.add_argument("--hot-expert-k", type=int, default=2)
    parser.add_argument("--adjust-expert-order", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--zigzag-block-schedule", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--compress-weight", action="store_true")
    parser.add_argument("--compress-cache", action="store_true")
    args = parser.parse_args()

    gpu_batch_sizes = parse_int_list(args.gpu_batch_sizes)
    num_gpu_batches_list = parse_int_list(args.num_gpu_batches_list)
    cases = [
        (gbs, n)
        for gbs in gpu_batch_sizes
        for n in num_gpu_batches_list
        if args.max_total_batch <= 0 or gbs * n <= args.max_total_batch
    ]
    if not cases:
        raise SystemExit("no cases selected")

    max_prompts = max(gbs * n for gbs, n in cases)
    if args.data_file:
        texts = read_prompt_lines(args.data_file)
    else:
        texts = load_wikitext103_texts(
            args.dataset_cache_dir, args.dataset_split, args.local_files_only)

    prompts = sample_prompts(texts, max_prompts, args.seed)
    prompt_dir = Path(tempfile.mkdtemp(prefix="mixtral_wt103_prompts_"))
    prompt_file = prompt_dir / "prompts.txt"
    write_prompt_file(prompts, prompt_file)
    print(f"Prompt file: {prompt_file}")

    jsonl_path = Path(args.out_jsonl)
    csv_path = Path(args.out_csv)
    done = completed_keys(jsonl_path) if args.resume else set()

    for gpu_batch_size, num_gpu_batches in cases:
        key = (gpu_batch_size, num_gpu_batches)
        if key in done:
            print(f"SKIP completed gpu_batch_size={gpu_batch_size} num_gpu_batches={num_gpu_batches}")
            continue

        cmd = build_run_command(args, prompt_file, gpu_batch_size, num_gpu_batches)
        print("RUN:", " ".join(cmd), flush=True)
        if args.dry_run:
            continue

        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        bench = extract_benchmark_json(proc.stdout)
        row = summarize_result(
            bench, proc.returncode, proc.stdout, gpu_batch_size, num_gpu_batches, args)
        append_jsonl(jsonl_path, row)
        rows = load_jsonl_rows(jsonl_path)
        write_csv(csv_path, rows)
        print(
            f"DONE gbs={gpu_batch_size} n={num_gpu_batches} "
            f"rc={proc.returncode} output_tok_s={row.get('output_tok_s'):.4f}",
            flush=True,
        )
        if proc.returncode != 0:
            print(row["error"], flush=True)

    if not args.dry_run:
        rows = load_jsonl_rows(jsonl_path)
        write_csv(csv_path, rows)
        print(f"Wrote {csv_path} and {jsonl_path}")


if __name__ == "__main__":
    main()
