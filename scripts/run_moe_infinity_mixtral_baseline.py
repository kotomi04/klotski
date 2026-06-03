#!/usr/bin/env python3
"""Run a MoE-Infinity Mixtral baseline with local HuggingFace weights.

MoE-Infinity exposes a HuggingFace-like generate API, but it does not expose
separate prefill/decode timers through the public example API. Therefore this
baseline records end-to-end generate wall time and reports:

    output_tok_s = output_tokens / generation_time_s

Keep prompt/gen/batch settings aligned with other scripts when comparing.
"""

import argparse
import csv
import json
import random
import sys
import time
import traceback
from pathlib import Path

import torch


DEFAULT_MODEL = "mistralai/Mixtral-8x7B-v0.1"
DEFAULT_CACHE_DIR = "/root/autodl-tmp/hf_cache"
DEFAULT_OFFLOAD_DIR = "/root/autodl-tmp/klotski/moe_infinity_offload"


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


def local_snapshot_for_model(model_id, cache_dir):
    if "/" not in model_id:
        return None
    repo_dir = Path(cache_dir) / "hub" / ("models--" + model_id.replace("/", "--"))
    ref_path = repo_dir / "refs" / "main"
    if not ref_path.exists():
        return None
    revision = ref_path.read_text(encoding="utf-8").strip()
    snapshot = repo_dir / "snapshots" / revision
    return str(snapshot) if snapshot.exists() else None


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


def write_csv(path, rows):
    fields = [
        "config",
        "model",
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
        "prefill_total_s",
        "decode_total_s",
        "method",
        "returncode",
        "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def completed_key_exists(jsonl_path, key):
    for row in load_jsonl_rows(jsonl_path):
        if row.get("returncode") == 0 and (
            row.get("config"),
            row.get("gpu_batch_size"),
            row.get("num_gpu_batches"),
            row.get("prompt_len"),
            row.get("gen_len"),
        ) == key:
            return True
    return False


def build_row(args, generation_time, output_tokens, error="", returncode=0):
    total_batch = args.gpu_batch_size * args.num_gpu_batches
    output_tok_s = output_tokens / generation_time if generation_time > 0 else 0.0
    return {
        "config": args.config_name,
        "model": args.model_path or args.model,
        "gpu_batch_size": args.gpu_batch_size,
        "num_gpu_batches": args.num_gpu_batches,
        "total_batch_size": total_batch,
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "output_tokens": output_tokens,
        "generation_time_s": generation_time,
        "output_tok_s": output_tok_s,
        "prefill_tok_s": "",
        "decode_tok_s": "",
        "prefill_total_s": "",
        "decode_total_s": "",
        "method": "moe_infinity",
        "returncode": returncode,
        "error": error,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--offload-dir", default=DEFAULT_OFFLOAD_DIR)
    parser.add_argument("--device-memory-ratio", type=float, default=0.75)
    parser.add_argument("--gpu-batch-size", type=int, default=16)
    parser.add_argument("--num-gpu-batches", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--gen-len", type=int, default=8)
    parser.add_argument("--data-file", type=str)
    parser.add_argument("--dataset-cache-dir", default="/root/autodl-tmp/hf_cache/datasets")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-csv", default="moe_infinity_mixtral_baseline.csv")
    parser.add_argument("--out-jsonl", default="moe_infinity_mixtral_baseline.jsonl")
    parser.add_argument("--config-name", default="moe_infinity")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    jsonl_path = Path(args.out_jsonl)
    csv_path = Path(args.out_csv)
    key = (
        args.config_name,
        args.gpu_batch_size,
        args.num_gpu_batches,
        args.prompt_len,
        args.gen_len,
    )
    if args.resume and completed_key_exists(jsonl_path, key):
        print(f"SKIP completed {args.config_name}")
        write_csv(csv_path, load_jsonl_rows(jsonl_path))
        return

    load_target = args.model_path or args.model
    if args.model_path is None and args.local_files_only:
        snapshot = local_snapshot_for_model(args.model, args.cache_dir)
        if snapshot:
            load_target = snapshot

    total_batch = args.gpu_batch_size * args.num_gpu_batches
    if args.data_file:
        texts = read_prompt_lines(args.data_file)
    else:
        texts = load_wikitext103_texts(
            args.dataset_cache_dir, args.dataset_split, args.local_files_only)
    prompts = sample_prompts(texts, total_batch, args.seed)

    print(
        "RUN MoE-Infinity baseline: "
        f"model={load_target} gpu_batch_size={args.gpu_batch_size} "
        f"num_gpu_batches={args.num_gpu_batches} prompt_len={args.prompt_len} "
        f"gen_len={args.gen_len} device_memory_ratio={args.device_memory_ratio}",
        flush=True,
    )
    if args.dry_run:
        return

    try:
        from transformers import AutoTokenizer
        from moe_infinity import MoE
    except Exception as exc:
        row = build_row(args, 0.0, 0, repr(exc) + "\n" + traceback.format_exc()[-4000:], 1)
        append_jsonl(jsonl_path, row)
        write_csv(csv_path, load_jsonl_rows(jsonl_path))
        print(f"ERROR {repr(exc)}", flush=True)
        raise

    Path(args.offload_dir).mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        load_target,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    config = {
        "offload_path": args.offload_dir,
        "device_memory_ratio": args.device_memory_ratio,
    }

    try:
        print("LOAD MoE-Infinity model ...", flush=True)
        model = MoE(load_target, config)
        print("LOAD MoE-Infinity model done", flush=True)

        generation_time = 0.0
        output_tokens = 0
        for i in range(args.num_gpu_batches):
            begin = i * args.gpu_batch_size
            end = begin + args.gpu_batch_size
            encoded = tokenizer(
                prompts[begin:end],
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=args.prompt_len,
            )
            input_ids = encoded.input_ids.to("cuda:0")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                output_ids = model.generate(input_ids, max_new_tokens=args.gen_len)
            except TypeError:
                output_ids = model.generate(input_ids)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            generation_time += elapsed
            produced = max(0, int(output_ids.shape[-1]) - int(input_ids.shape[-1]))
            if produced == 0:
                produced = args.gen_len
            output_tokens += args.gpu_batch_size * min(produced, args.gen_len)
            print(
                f"micro_batch={i + 1}/{args.num_gpu_batches} "
                f"time_s={elapsed:.4f} output_tokens={output_tokens}",
                flush=True,
            )

        row = build_row(args, generation_time, output_tokens)
    except Exception as exc:
        row = build_row(args, 0.0, 0, repr(exc) + "\n" + traceback.format_exc()[-4000:], 1)
        append_jsonl(jsonl_path, row)
        write_csv(csv_path, load_jsonl_rows(jsonl_path))
        print(f"ERROR {repr(exc)}", flush=True)
        raise

    append_jsonl(jsonl_path, row)
    write_csv(csv_path, load_jsonl_rows(jsonl_path))
    print("BENCHMARK_JSON " + json.dumps(row, sort_keys=True), flush=True)
    print(
        f"DONE {args.config_name} output_tok_s={row['output_tok_s']:.4f} "
        f"generation_time_s={row['generation_time_s']:.4f}",
        flush=True,
    )
    print(f"Wrote {csv_path} and {jsonl_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit(1)
