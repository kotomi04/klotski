"""Collect a Klotski-style expert correlation table from WikiText-2.

This script samples WikiText-2 texts, tokenizes them to fixed-length prompts,
and runs mixtral_new.py with expert selection tracing enabled. The output JSON
stores transition counts from layer i expert -> layer i+1 expert.
"""

import argparse
import os
import subprocess
import sys

import numpy as np
from transformers import AutoTokenizer

from flexllmgen.mixtral_new import _hf_mixtral_name

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DEFAULT_MIXTRAL_WEIGHT_PATH = os.path.join(REPO_ROOT, "mixtral_weights")
DEFAULT_MIXTRAL_OFFLOAD_DIR = os.path.join(REPO_ROOT, "mixtral_offload_dir")
SAFE_MIXTRAL_PERCENT = [0, 0, 100, 0, 100, 0]


def load_wikitext2_texts(split, cache_dir, local_files_only):
    try:
        from datasets import DownloadConfig, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The datasets package is required. Install it or provide a local "
            "WikiText-2 cache first.") from exc

    dataset = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split=split,
        cache_dir=cache_dir,
        download_mode="reuse_dataset_if_exists",
        download_config=DownloadConfig(local_files_only=local_files_only),
        verification_mode="no_checks",
        trust_remote_code=False,
    )
    return [x["text"].strip() for x in dataset if x["text"].strip()]


def sample_prompts(texts, tokenizer, num_prompts, prompt_len, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(texts))
    prompts = []
    buffer = []

    for idx in order:
        buffer.append(texts[int(idx)])
        text = "\n\n".join(buffer)
        ids = tokenizer(text, add_special_tokens=True).input_ids
        if len(ids) >= prompt_len:
            prompts.append(tokenizer.decode(ids[:prompt_len], skip_special_tokens=True))
            buffer = []
            if len(prompts) == num_prompts:
                break

    if len(prompts) < num_prompts:
        raise RuntimeError(
            f"Only collected {len(prompts)} prompts; need {num_prompts}. "
            "Try a smaller prompt length or a larger split.")
    return prompts


def write_prompts(path, prompts):
    with open(path, "w") as fout:
        for prompt in prompts:
            fout.write(prompt.replace("\n", "\\n") + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=REPO_ROOT)
    parser.add_argument("--model", default="mistralai/Mixtral-8x7B-v0.1")
    parser.add_argument("--path", default=DEFAULT_MIXTRAL_WEIGHT_PATH)
    parser.add_argument("--offload-dir", default=DEFAULT_MIXTRAL_OFFLOAD_DIR)
    parser.add_argument("--split", default="train")
    parser.add_argument("--dataset-cache-dir")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-batches", type=int, default=1)
    parser.add_argument("--gen-len", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--percent", nargs="+", type=int,
                        default=SAFE_MIXTRAL_PERCENT)
    parser.add_argument("--pin-weight", default="false")
    parser.add_argument("--multi-batch-shared-experts", default="false")
    parser.add_argument("--compress-weight", action="store_true")
    parser.add_argument("--compress-cache", action="store_true")
    parser.add_argument("--prompts-output", default="wikitext2_corr_prompts.txt")
    parser.add_argument("--output", default="expert_corr_wikitext2.json")
    parser.add_argument("--csv-output", default="expert_corr_wikitext2.csv")
    args = parser.parse_args()

    total_prompts = args.batch_size * args.num_batches
    tokenizer = AutoTokenizer.from_pretrained(
        _hf_mixtral_name(args.model), padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = load_wikitext2_texts(
        args.split, args.dataset_cache_dir, local_files_only=not args.allow_download)
    prompts = sample_prompts(texts, tokenizer, total_prompts, args.prompt_len, args.seed)
    prompts_path = os.path.abspath(os.path.expanduser(args.prompts_output))
    write_prompts(prompts_path, prompts)

    cmd = [
        sys.executable,
        "-m",
        "flexllmgen.mixtral_new",
        "--model",
        args.model,
        "--path",
        args.path,
        "--offload-dir",
        args.offload_dir,
        "--prompt-file",
        prompts_path,
        "--prompt-len",
        str(args.prompt_len),
        "--gen-len",
        str(args.gen_len),
        "--gpu-batch-size",
        str(args.batch_size),
        "--num-gpu-batches",
        str(args.num_batches),
        "--percent",
        *[str(x) for x in args.percent],
        "--pin-weight",
        args.pin_weight,
        "--multi-batch-shared-experts",
        args.multi_batch_shared_experts,
        "--collect-expert-correlation",
        "--expert-correlation-output",
        args.output,
        "--expert-correlation-csv",
        args.csv_output,
    ]
    if args.compress_weight:
        cmd.append("--compress-weight")
    if args.compress_cache:
        cmd.append("--compress-cache")

    print("Wrote sampled prompts to", prompts_path, flush=True)
    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=args.repo_root)
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
