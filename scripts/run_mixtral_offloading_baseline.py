#!/usr/bin/env python3
"""Run dvmazur/mixtral-offloading as a benchmark baseline.

This baseline requires the external repo:
  /root/autodl-tmp/mixtral-offloading

and the quantized checkpoint used by its demo:
  lavawolfiee/Mixtral-8x7B-Instruct-v0.1-offloading-demo

The script reports wall-clock generate throughput:
  output_tok_s = output_tokens / generation_time_s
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


DEFAULT_REPO_DIR = "/root/autodl-tmp/mixtral-offloading"
DEFAULT_MODEL_NAME = "mistralai/Mixtral-8x7B-Instruct-v0.1"
DEFAULT_QUANT_NAME = "lavawolfiee/Mixtral-8x7B-Instruct-v0.1-offloading-demo"
DEFAULT_CACHE_DIR = "/root/autodl-tmp/hf_cache"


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
        "state_path",
        "gpu_batch_size",
        "num_gpu_batches",
        "total_batch_size",
        "prompt_len",
        "gen_len",
        "output_tokens",
        "generation_time_s",
        "output_tok_s",
        "method",
        "offload_per_layer",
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
            row.get("offload_per_layer"),
        ) == key:
            return True
    return False


def build_row(args, state_path, generation_time, output_tokens, error="", returncode=0):
    total_batch = args.gpu_batch_size * args.num_gpu_batches
    return {
        "config": args.config_name,
        "model": args.model_name,
        "state_path": str(state_path),
        "gpu_batch_size": args.gpu_batch_size,
        "num_gpu_batches": args.num_gpu_batches,
        "total_batch_size": total_batch,
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "output_tokens": output_tokens,
        "generation_time_s": generation_time,
        "output_tok_s": output_tokens / generation_time if generation_time > 0 else 0.0,
        "method": "mixtral_offloading",
        "offload_per_layer": args.offload_per_layer,
        "returncode": returncode,
        "error": error,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", default=DEFAULT_REPO_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--quantized-model-name", default=DEFAULT_QUANT_NAME)
    parser.add_argument("--state-path", default=None)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--gpu-batch-size", type=int, default=16)
    parser.add_argument("--num-gpu-batches", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--gen-len", type=int, default=8)
    parser.add_argument("--offload-per-layer", type=int, default=4)
    parser.add_argument("--data-file", type=str)
    parser.add_argument("--dataset-cache-dir", default="/root/autodl-tmp/hf_cache/datasets")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-csv", default="mixtral_offloading_baseline.csv")
    parser.add_argument("--out-jsonl", default="mixtral_offloading_baseline.jsonl")
    parser.add_argument("--config-name", default="mixtral_offloading")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    repo_dir = Path(args.repo_dir)
    jsonl_path = Path(args.out_jsonl)
    csv_path = Path(args.out_csv)
    state_path = args.state_path or local_snapshot_for_model(args.quantized_model_name, args.cache_dir)
    if state_path is None:
        state_path = str(Path(args.cache_dir) / "hub" / ("models--" + args.quantized_model_name.replace("/", "--")))
    state_path = Path(state_path)

    key = (
        args.config_name,
        args.gpu_batch_size,
        args.num_gpu_batches,
        args.prompt_len,
        args.gen_len,
        args.offload_per_layer,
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

    print(
        "RUN Mixtral-Offloading baseline: "
        f"repo={repo_dir} state_path={state_path} gpu_batch_size={args.gpu_batch_size} "
        f"num_gpu_batches={args.num_gpu_batches} prompt_len={args.prompt_len} "
        f"gen_len={args.gen_len} offload_per_layer={args.offload_per_layer}",
        flush=True,
    )
    if args.dry_run:
        return

    if not repo_dir.exists():
        raise RuntimeError(f"repo dir not found: {repo_dir}")
    sys.path.insert(0, str(repo_dir))

    try:
        from hqq.core.quantize import BaseQuantizeConfig
        from transformers import AutoConfig, AutoTokenizer
        from src.build_model import OffloadConfig, QuantConfig, build_model
    except Exception as exc:
        row = build_row(args, state_path, 0.0, 0, repr(exc) + "\n" + traceback.format_exc()[-4000:], 1)
        append_jsonl(jsonl_path, row)
        write_csv(csv_path, load_jsonl_rows(jsonl_path))
        print(f"ERROR {repr(exc)}", flush=True)
        raise

    try:
        if not (state_path / "model.safetensors.index.json").exists():
            raise RuntimeError(
                f"quantized state_path is missing model.safetensors.index.json: {state_path}. "
                f"Download {args.quantized_model_name} first."
            )

        device = torch.device("cuda:0")
        config = AutoConfig.from_pretrained(str(state_path), local_files_only=args.local_files_only)
        num_experts = config.num_local_experts
        offload_config = OffloadConfig(
            main_size=config.num_hidden_layers * (num_experts - args.offload_per_layer),
            offload_size=config.num_hidden_layers * args.offload_per_layer,
            buffer_size=4,
            offload_per_layer=args.offload_per_layer,
        )
        attn_config = BaseQuantizeConfig(
            nbits=4,
            group_size=64,
            quant_zero=True,
            quant_scale=True,
        )
        attn_config["scale_quant_params"]["group_size"] = 256
        ffn_config = BaseQuantizeConfig(
            nbits=2,
            group_size=16,
            quant_zero=True,
            quant_scale=True,
        )
        quant_config = QuantConfig(ffn_config=ffn_config, attn_config=attn_config)

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        print("LOAD Mixtral-Offloading model ...", flush=True)
        model = build_model(
            device=device,
            quant_config=quant_config,
            offload_config=offload_config,
            state_path=str(state_path),
        )
        model.eval()
        print("LOAD Mixtral-Offloading model done", flush=True)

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
            input_ids = encoded.input_ids.to(device)
            attention_mask = encoded.attention_mask.to(device)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            result = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                max_new_tokens=args.gen_len,
                pad_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
            )
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            generation_time += elapsed
            produced = max(0, int(result["sequences"].shape[-1]) - int(input_ids.shape[-1]))
            if produced == 0:
                produced = args.gen_len
            output_tokens += args.gpu_batch_size * min(produced, args.gen_len)
            print(
                f"micro_batch={i + 1}/{args.num_gpu_batches} "
                f"time_s={elapsed:.4f} output_tokens={output_tokens}",
                flush=True,
            )

        row = build_row(args, state_path, generation_time, output_tokens)
    except Exception as exc:
        row = build_row(args, state_path, 0.0, 0, repr(exc) + "\n" + traceback.format_exc()[-4000:], 1)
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
