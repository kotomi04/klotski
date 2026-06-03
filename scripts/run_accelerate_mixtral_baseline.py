#!/usr/bin/env python3
"""Run a HuggingFace Accelerate-style Mixtral offload baseline.

This script is intentionally separate from flexllmgen.mixtral_new. It loads a
HuggingFace CausalLM with device_map/offload hooks, runs the same prompt/gen
shape used by the local Mixtral experiments, and reports throughput as:

    output_tokens / (prefill_total_s + decode_total_s)

The script processes num_gpu_batches micro-batches sequentially. This keeps the
reported total batch shape comparable with the local experiments while avoiding
forcing HuggingFace/Accelerate to allocate the full total batch at once.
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
DEFAULT_OFFLOAD_DIR = "/root/autodl-tmp/klotski/accelerate_offload"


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


def dtype_from_name(name):
    mapping = {
        "auto": "auto",
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"unsupported torch dtype: {name}")
    return mapping[name]


def synchronize_if_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def first_execution_device(model):
    if hasattr(model, "hf_device_map"):
        for device in model.hf_device_map.values():
            if isinstance(device, int):
                return torch.device(f"cuda:{device}")
            if isinstance(device, str) and device.startswith("cuda"):
                return torch.device(device)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def model_inputs_to_device(inputs, device):
    return {k: v.to(device) for k, v in inputs.items()}


@torch.inference_mode()
def run_one_micro_batch(model, tokenizer, prompts, prompt_len, gen_len, device):
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=prompt_len,
    )
    encoded = model_inputs_to_device(encoded, device)

    synchronize_if_cuda()
    prefill_start = time.perf_counter()
    outputs = model(**encoded, use_cache=True)
    synchronize_if_cuda()
    prefill_total = time.perf_counter() - prefill_start

    past_key_values = outputs.past_key_values
    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    attention_mask = encoded.get("attention_mask")

    synchronize_if_cuda()
    decode_start = time.perf_counter()
    for step in range(gen_len):
        if step > 0:
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        if attention_mask is not None:
            attention_mask = torch.cat(
                [attention_mask, torch.ones_like(next_token, device=attention_mask.device)],
                dim=1,
            )
        outputs = model(
            input_ids=next_token,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
    synchronize_if_cuda()
    decode_total = time.perf_counter() - decode_start

    return prefill_total, decode_total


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


def build_row(args, prefill_total, decode_total, error="", returncode=0):
    total_batch = args.gpu_batch_size * args.num_gpu_batches
    output_tokens = total_batch * args.gen_len
    generation_time = prefill_total + decode_total
    output_tok_s = output_tokens / generation_time if generation_time > 0 else 0.0
    prefill_model_tokens = total_batch * args.prompt_len
    decode_model_tokens = total_batch * args.gen_len
    return {
        "config": args.config_name,
        "model": args.model,
        "gpu_batch_size": args.gpu_batch_size,
        "num_gpu_batches": args.num_gpu_batches,
        "total_batch_size": total_batch,
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "output_tokens": output_tokens,
        "generation_time_s": generation_time,
        "output_tok_s": output_tok_s,
        "prefill_tok_s": prefill_model_tokens / prefill_total if prefill_total > 0 else 0.0,
        "decode_tok_s": decode_model_tokens / decode_total if decode_total > 0 else 0.0,
        "prefill_total_s": prefill_total,
        "decode_total_s": decode_total,
        "method": "hf_accelerate_device_map_offload",
        "returncode": returncode,
        "error": error,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-path", default=None,
                        help="Optional local HuggingFace model directory. Overrides --model for loading.")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--offload-dir", default=DEFAULT_OFFLOAD_DIR)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--experts-implementation", default="eager",
                        choices=["eager", "batched_mm", "grouped_mm", "sonicmoe"],
                        help="Transformers MoE expert implementation. Default eager avoids grouped_mm GPU support issues.")
    parser.add_argument("--max-gpu-memory", default=None,
                        help='Optional max memory for GPU 0, e.g. "28GiB".')
    parser.add_argument("--max-cpu-memory", default=None,
                        help='Optional max CPU memory, e.g. "80GiB".')
    parser.add_argument("--torch-dtype", default="float16")
    parser.add_argument("--gpu-batch-size", type=int, default=16)
    parser.add_argument("--num-gpu-batches", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--gen-len", type=int, default=8)
    parser.add_argument("--data-file", type=str)
    parser.add_argument("--dataset-cache-dir", default="/root/autodl-tmp/hf_cache/datasets")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-csv", default="accelerate_mixtral_baseline.csv")
    parser.add_argument("--out-jsonl", default="accelerate_mixtral_baseline.jsonl")
    parser.add_argument("--config-name", default="accelerate_offload")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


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


def record_failure(args, jsonl_path, csv_path, exc):
    row = build_row(
        args,
        0.0,
        0.0,
        error=repr(exc) + "\n" + traceback.format_exc()[-4000:],
        returncode=1,
    )
    append_jsonl(jsonl_path, row)
    write_csv(csv_path, load_jsonl_rows(jsonl_path))
    print(f"ERROR {repr(exc)}", flush=True)
    print(f"Wrote failure to {csv_path} and {jsonl_path}", flush=True)


def main():
    args = parse_args()
    jsonl_path = Path(args.out_jsonl)
    csv_path = Path(args.out_csv)
    load_target = args.model_path or args.model
    if args.model_path is None and args.local_files_only:
        snapshot = local_snapshot_for_model(args.model, args.cache_dir)
        if snapshot:
            load_target = snapshot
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

    total_batch = args.gpu_batch_size * args.num_gpu_batches
    if args.data_file:
        texts = read_prompt_lines(args.data_file)
    else:
        texts = load_wikitext103_texts(
            args.dataset_cache_dir, args.dataset_split, args.local_files_only)
    prompts = sample_prompts(texts, total_batch, args.seed)

    max_memory = None
    if args.max_gpu_memory or args.max_cpu_memory:
        max_memory = {}
        if args.max_gpu_memory:
            max_memory[0] = args.max_gpu_memory
        if args.max_cpu_memory:
            max_memory["cpu"] = args.max_cpu_memory

    print(
        "RUN accelerate baseline: "
        f"model={load_target} gpu_batch_size={args.gpu_batch_size} "
        f"num_gpu_batches={args.num_gpu_batches} prompt_len={args.prompt_len} "
        f"gen_len={args.gen_len} device_map={args.device_map}",
        flush=True,
    )
    if args.dry_run:
        return

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        record_failure(args, jsonl_path, csv_path, exc)
        raise

    Path(args.offload_dir).mkdir(parents=True, exist_ok=True)
    print("LOAD tokenizer ...", flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            load_target,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
    except Exception as exc:
        record_failure(args, jsonl_path, csv_path, exc)
        raise
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs = {
        "torch_dtype": dtype_from_name(args.torch_dtype),
        "device_map": args.device_map,
        "offload_folder": args.offload_dir,
        "cache_dir": args.cache_dir,
        "low_cpu_mem_usage": True,
        "local_files_only": args.local_files_only,
        "experts_implementation": args.experts_implementation,
    }
    if max_memory is not None:
        load_kwargs["max_memory"] = max_memory

    try:
        print("LOAD model ...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(load_target, **load_kwargs)
        print("LOAD model done", flush=True)
        if hasattr(model, "hf_device_map"):
            print("DEVICE_MAP " + json.dumps(model.hf_device_map, sort_keys=True, default=str),
                  flush=True)
        model.eval()
        device = first_execution_device(model)
        print(f"EXECUTION_DEVICE {device}", flush=True)

        prefill_total = 0.0
        decode_total = 0.0
        for i in range(args.num_gpu_batches):
            begin = i * args.gpu_batch_size
            end = begin + args.gpu_batch_size
            p_s, d_s = run_one_micro_batch(
                model,
                tokenizer,
                prompts[begin:end],
                args.prompt_len,
                args.gen_len,
                device,
            )
            prefill_total += p_s
            decode_total += d_s
            print(
                f"micro_batch={i + 1}/{args.num_gpu_batches} "
                f"prefill_s={p_s:.4f} decode_s={d_s:.4f}",
                flush=True,
            )

        row = build_row(args, prefill_total, decode_total)
    except Exception as exc:
        record_failure(args, jsonl_path, csv_path, exc)
        raise

    append_jsonl(jsonl_path, row)
    rows = load_jsonl_rows(jsonl_path)
    write_csv(csv_path, rows)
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
