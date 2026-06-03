#!/usr/bin/env python3
"""Run a fixed bs=16,n=4 Mixtral ablation with aligned prompts.

The five configurations are cumulative:
1. simple_pipeline: n=1, no multi-batch overlap, no hot prefetch, no reorder,
   no quant.
1b. quant_only: n=1, only add weight compression.
2. multi_batch_overlap: add multi-batch shared expert loading.
2b. multi_batch_quant: add weight compression on top of multi-batch shared.
3. hot_prefetch: add hot expert prefetch and next attention/gate prefetch.
4. prefetch_reorder: add hot-first expert order and transfer-completion-order.
5. quantized: add weight compression.

Zigzag block schedule is enabled whenever hot expert prefetch is enabled.

Throughput is output tokens divided by prefill_total_s + decode_total_s.
"""

import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path


DEFAULT_PERCENT = [0, 60, 100, 0, 100, 0]


CONFIGS = [
    {
        "name": "1_simple_pipeline",
        "num_gpu_batches": 1,
        "multi_batch_shared_experts": False,
        "hot_expert_prefetch": False,
        "adjust_expert_order": False,
        "compress_weight": False,
    },
    {
        "name": "1b_quant_only",
        "num_gpu_batches": 1,
        "multi_batch_shared_experts": False,
        "hot_expert_prefetch": False,
        "adjust_expert_order": False,
        "compress_weight": True,
    },
    {
        "name": "2_multi_batch_overlap",
        "multi_batch_shared_experts": True,
        "hot_expert_prefetch": False,
        "adjust_expert_order": False,
        "compress_weight": False,
    },
    {
        "name": "2b_multi_batch_quant",
        "multi_batch_shared_experts": True,
        "hot_expert_prefetch": False,
        "adjust_expert_order": False,
        "compress_weight": True,
    },
    {
        "name": "3_hot_prefetch",
        "multi_batch_shared_experts": True,
        "hot_expert_prefetch": True,
        "adjust_expert_order": False,
        "compress_weight": False,
    },
    {
        "name": "4_prefetch_reorder",
        "multi_batch_shared_experts": True,
        "hot_expert_prefetch": True,
        "adjust_expert_order": True,
        "compress_weight": False,
    },
    {
        "name": "5_quantized",
        "multi_batch_shared_experts": True,
        "hot_expert_prefetch": True,
        "adjust_expert_order": True,
        "compress_weight": True,
    },
]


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


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as fout:
        fout.write(json.dumps(row, sort_keys=True) + "\n")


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


def completed_keys(jsonl_path):
    done = set()
    for row in load_jsonl_rows(jsonl_path):
        if row.get("returncode") == 0:
            done.add((
                row.get("config"),
                row.get("gpu_batch_size"),
                row.get("num_gpu_batches"),
            ))
    return done


def write_csv(path, rows):
    fields = [
        "config",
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
        "multi_batch_shared_experts",
        "hot_expert_prefetch",
        "adjust_expert_order",
        "transfer_completion_order",
        "zigzag_block_schedule",
        "compress_weight",
        "returncode",
        "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def config_num_gpu_batches(args, config):
    return int(config.get("num_gpu_batches", args.num_gpu_batches))


def build_command(args, prompt_file, config):
    num_gpu_batches = config_num_gpu_batches(args, config)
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
        str(num_gpu_batches),
        "--percent",
        *[str(x) for x in args.percent],
        "--multi-batch-shared-experts",
        "true" if config["multi_batch_shared_experts"] else "false",
        "--print-benchmark-json",
    ]
    if config["hot_expert_prefetch"]:
        cmd.append("--hot-expert-prefetch")
        if args.expert_correlation_input:
            cmd.extend(["--expert-correlation-input", args.expert_correlation_input])
        cmd.extend(["--hot-expert-k", str(args.hot_expert_k)])
    if config["hot_expert_prefetch"]:
        cmd.append("--zigzag-block-schedule")
    if config["adjust_expert_order"]:
        cmd.append("--adjust-expert-order")
    if config["compress_weight"]:
        cmd.append("--compress-weight")
    return cmd


def summarize(config, bench, returncode, output, args):
    num_gpu_batches = config_num_gpu_batches(args, config)
    total_batch = args.gpu_batch_size * num_gpu_batches
    measured_gen_len = bench.get("measured_gen_len", args.gen_len) if bench else args.gen_len
    output_tokens = total_batch * measured_gen_len
    prefill_total = float(bench.get("prefill_total_s", 0.0)) if bench else 0.0
    decode_total = float(bench.get("decode_total_s", 0.0)) if bench else 0.0
    generation_time = prefill_total + decode_total
    output_tok_s = output_tokens / generation_time if generation_time > 0 else 0.0
    row = {
        "config": config["name"],
        "gpu_batch_size": args.gpu_batch_size,
        "num_gpu_batches": num_gpu_batches,
        "total_batch_size": total_batch,
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "output_tokens": output_tokens,
        "generation_time_s": generation_time,
        "output_tok_s": output_tok_s,
        "multi_batch_shared_experts": config["multi_batch_shared_experts"],
        "hot_expert_prefetch": config["hot_expert_prefetch"],
        "adjust_expert_order": config["adjust_expert_order"],
        "compress_weight": config["compress_weight"],
        "returncode": returncode,
        "error": "" if returncode == 0 else output[-1000:],
    }
    if bench:
        row.update({
            "prefill_tok_s": bench.get("prefill_tok_s"),
            "decode_tok_s": bench.get("decode_tok_s"),
            "method": bench.get("method"),
            "transfer_completion_order": bench.get("transfer_completion_order"),
            "zigzag_block_schedule": bench.get("zigzag_block_schedule"),
            "benchmark": bench,
        })
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-batch-size", type=int, default=16)
    parser.add_argument("--num-gpu-batches", type=int, default=4)
    parser.add_argument("--percent", nargs=6, type=int, default=DEFAULT_PERCENT)
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--gen-len", type=int, default=8)
    parser.add_argument("--data-file", type=str)
    parser.add_argument("--dataset-cache-dir", default="/root/autodl-tmp/hf_cache/datasets")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--expert-correlation-input", default="expert_corr_mixtral8x7b_wikitext2.json")
    parser.add_argument("--hot-expert-k", type=int, default=2)
    parser.add_argument("--out-csv", default="mixtral_bs16_n4_ablation.csv")
    parser.add_argument("--out-jsonl", default="mixtral_bs16_n4_ablation.jsonl")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-configs", default="",
                        help="Comma-separated config names to skip, e.g. 3_hot_prefetch.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    total_batch = args.gpu_batch_size * max(
        config_num_gpu_batches(args, config) for config in CONFIGS)
    if args.data_file:
        texts = read_prompt_lines(args.data_file)
    else:
        texts = load_wikitext103_texts(
            args.dataset_cache_dir, args.dataset_split, args.local_files_only)

    prompts = sample_prompts(texts, total_batch, args.seed)
    prompt_dir = Path(tempfile.mkdtemp(prefix="mixtral_bs16_n4_ablation_"))
    prompt_file = prompt_dir / "prompts.txt"
    write_prompt_file(prompts, prompt_file)
    print(f"Prompt file: {prompt_file}")

    jsonl_path = Path(args.out_jsonl)
    csv_path = Path(args.out_csv)
    done = completed_keys(jsonl_path) if args.resume else set()
    skip_configs = {x.strip() for x in args.skip_configs.split(",") if x.strip()}

    for config in CONFIGS:
        if config["name"] in skip_configs:
            print(f"SKIP requested {config['name']}")
            continue
        key = (config["name"], args.gpu_batch_size, config_num_gpu_batches(args, config))
        if key in done:
            print(f"SKIP completed {config['name']}")
            continue
        cmd = build_command(args, prompt_file, config)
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
        row = summarize(config, bench, proc.returncode, proc.stdout, args)
        append_jsonl(jsonl_path, row)
        rows = load_jsonl_rows(jsonl_path)
        write_csv(csv_path, rows)
        print(
            f"DONE {config['name']} rc={proc.returncode} "
            f"output_tok_s={row.get('output_tok_s'):.4f}",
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
