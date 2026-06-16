# Klotski Reproduction on FlexLLMGen

This repository is a reproduction-oriented implementation of Klotski-style
expert-aware offloading for Mixtral MoE inference. It is built on top of
FlexLLMGen and extends it with Mixtral execution, expert-level loading,
multi-batch expert sharing, hot expert prefetching, expert execution reordering,
zigzag block scheduling, and quantized weight transfer.

The main implementation is in `flexllmgen/mixtral_new.py`.

## Environment

Install the Python package in editable mode:

```powershell
pip install -e .
```

Install runtime dependencies according to your CUDA/PyTorch environment. The
project expects PyTorch and Hugging Face Transformers to be available.

## Run Mixtral-8x7B

The default model is `mistralai/Mixtral-8x7B-v0.1`. Weights are stored under
`mixtral_weights` by default and temporary offloaded tensors are stored under
`mixtral_offload_dir`.

### Basic Routed-Expert Offload

```powershell
python -m flexllmgen.mixtral_new `
  --model mistralai/Mixtral-8x7B-v0.1 `
  --path .\mixtral_weights `
  --offload-dir .\mixtral_offload_dir `
  --percent 0 0 100 0 100 0 `
  --gpu-batch-size 1 `
  --num-gpu-batches 1 `
  --prompt-len 128 `
  --gen-len 32
```

`--percent` follows the FlexLLMGen convention:

```text
weight_gpu weight_cpu cache_gpu cache_cpu activation_gpu activation_cpu
```

The disk percentage is inferred as `100 - gpu - cpu` for each tensor type.

### Klotski-Style Full Configuration

```powershell
python -m flexllmgen.mixtral_new `
  --model mistralai/Mixtral-8x7B-v0.1 `
  --path .\mixtral_weights `
  --offload-dir .\mixtral_offload_dir `
  --percent 0 60 100 0 100 0 `
  --gpu-batch-size 4 `
  --num-gpu-batches 4 `
  --prompt-len 64 `
  --gen-len 8 `
  --multi-batch-shared-experts true `
  --hot-expert-prefetch `
  --expert-correlation-input expert_corr_mixtral8x7b_wikitext2.json `
  --hot-expert-k 2 `
  --adjust-expert-order `
  --zigzag-block-schedule `
  --compress-weight `
  --print-benchmark-json
```

If the expert correlation table is not available, first collect one:

```powershell
python -m flexllmgen.mixtral_new `
  --model mistralai/Mixtral-8x7B-v0.1 `
  --path .\mixtral_weights `
  --offload-dir .\mixtral_offload_dir `
  --percent 0 60 100 0 100 0 `
  --gpu-batch-size 4 `
  --num-gpu-batches 2 `
  --prompt-len 512 `
  --gen-len 8 `
  --collect-expert-correlation `
  --expert-correlation-output expert_corr_mixtral8x7b_wikitext2.json `
  --expert-correlation-csv expert_corr_mixtral8x7b_wikitext2.csv
```

## Command-line Arguments

The main entry point is:

```powershell
python -m flexllmgen.mixtral_new [arguments]
```

### Model and Storage

- `--model`: Hugging Face model name. The default is
  `mistralai/Mixtral-8x7B-v0.1`.
- `--path`: local directory used to store converted Mixtral weights. The default
  is `mixtral_weights`. The code expects a converted numpy-style weight
  directory under this path.
- `--offload-dir`: directory used for disk offloading. Put this on a fast SSD or
  NVMe device when possible.
- `--percent`: tensor placement policy inherited from FlexLLMGen. It takes six
  integers:

```text
weight_gpu weight_cpu cache_gpu cache_cpu activation_gpu activation_cpu
```

For each tensor type, the remaining percentage is placed on disk. For example:

```text
0 60 100 0 100 0
```

means weights are `0%` GPU, `60%` CPU, `40%` disk; KV cache is `100%` GPU; and
activations are `100%` GPU. The safe default is `0 0 100 0 100 0`, which keeps
weights on disk and keeps cache/activations on GPU.

- `--pin-weight`: whether to use pinned CPU memory for weights. Pinned memory can
  improve CPU-to-GPU transfer speed, but increases CPU memory pressure.

### Input and Generation

- `--prompt`: prompt text used for generation. The default is
  `Paris is the capital city of`.
- `--prompt-file`: file containing prompt text. If set, this is used instead of
  `--prompt`.
- `--prompt-len`: fixed input length used by the benchmark input builder.
  Prompts are padded or truncated to this length.
- `--gen-len`: number of new tokens to generate.
- `--cut-gen-len`: optional measured generation length. This is useful when
  allocating a longer output buffer but measuring only part of the generation.
- `--do-sample`: enable sampling instead of greedy decoding.
- `--temperature`: sampling temperature used when `--do-sample` is enabled.

### Batch and Pipeline Shape

- `--gpu-batch-size`: number of prompts in one micro-batch.
- `--num-gpu-batches`: number of micro-batches. The total batch size is:

```text
gpu_batch_size * num_gpu_batches
```

Larger `--num-gpu-batches` gives the scheduler more chances to share experts
across micro-batches, but it also increases total work and memory pressure.

- `--multi-batch-shared-experts`: enables the main Klotski-style multi-batch
  optimization. When enabled, the MoE layer first computes gate results for all
  micro-batches, merges their required expert IDs, loads each required expert
  once, and then computes all matching tokens.

### Quantization

- `--compress-weight`: enables 4-bit HQQ-style weight compression. This reduces
  expert weight transfer volume and is usually important for offloading
  throughput.
- `--compress-cache`: enables 4-bit KV cache compression. This can reduce cache
  memory usage, but may add extra compression/decompression overhead.

### Hot Expert Prefetch

- `--hot-expert-prefetch`: enables hot expert prediction and prefetching. The
  scheduler predicts likely experts for the next MoE layer and starts loading
  them before the gate result is known.
- `--expert-correlation-input`: JSON file containing an offline expert
  correlation table. This is used by `--hot-expert-prefetch`.
- `--hot-expert-k`: number of predicted hot experts to prefetch per MoE layer.
  If unset, it defaults to the model's `num_experts_per_tok`, which is `2` for
  Mixtral.
- `--collect-expert-correlation`: records expert selections during inference and
  builds an expert correlation table.
- `--expert-correlation-output`: JSON output path for the collected correlation
  table.
- `--expert-correlation-csv`: optional CSV output path for the collected
  correlation table.

### Expert Reordering and Missing Expert Loading

- `--adjust-expert-order`: enables hot-first and transfer-completion-order expert
  execution. Already prefetched experts are computed first, and missing experts
  can be computed when their transfer finishes instead of strictly by expert ID.
- `--missing-expert-prefetch-window`: maximum number of missing experts loaded
  concurrently. The default is `4`. Larger values may improve overlap, but can
  also increase bandwidth contention and temporary memory usage.
- `--zigzag-block-schedule`: enables the current zigzag block scheduling
  prototype. It alternates micro-batch order at block granularity and combines
  this with asynchronous prefetching.

### Output and Measurement

- `--print-benchmark-json`: prints a JSON benchmark summary after generation.
  The summary includes throughput, tensor placement, enabled optimizations, MoE
  gate time, expert load time, expert compute time, missing expert wait time,
  prefetch wait time, and hot prefetch precision/recall.

## Implemented Klotski Mechanisms

This repository implements the following Klotski-related components:

- Mixtral MoE inference adapted to FlexLLMGen's GPU/CPU/disk hierarchy.
- Expert-level routed loading: after the router selects top-k experts, only the
  required experts are loaded.
- Multi micro-batch shared expert loading with
  `--multi-batch-shared-experts true`.
- Hot expert prediction and prefetching with `--hot-expert-prefetch`.
- Offline expert correlation table collection and runtime correlation updates.
- Missing expert asynchronous loading with a configurable prefetch window.
- Expert execution order adjustment based on hot experts and transfer completion
  order with `--adjust-expert-order`.
- Zigzag block schedule prototype with `--zigzag-block-schedule`.
- 4-bit HQQ-style weight compression with `--compress-weight`.
- KV cache compression support with `--compress-cache`.
- Benchmark statistics for prefill/decode throughput, MoE gate time, expert load
  time, expert compute time, missing expert wait time, and hot prefetch
  precision/recall.

## Useful Benchmark Scripts

Run the bs16/n4 ablation:

```powershell
python scripts\run_mixtral_bs16_n4_ablation.py
```

Run a WikiText-103 sweep:

```powershell
python scripts\run_mixtral_wikitext103_sweep.py `
  --hot-expert-prefetch `
  --adjust-expert-order `
  --zigzag-block-schedule `
  --compress-weight
```

Run the Hugging Face Accelerate offload baseline:

```powershell
python scripts\run_accelerate_mixtral_baseline.py
```

## Current Gaps Compared with the Full Klotski Paper

This is not yet a complete reproduction of the full Klotski system. The main
missing or partial pieces are:

- No full global event-driven MoE scheduler.
- Zigzag block scheduling is a prototype rather than a full cross-layer
  wavefront pipeline.
- Hot expert compute does not fully hide cold expert transfer in all cases.
- Tensor placement is manually controlled by `--percent`; there is no automatic
  constraint-sensitive planner.
- Runtime hot expert adaptation uses cumulative counts only, without sliding
  windows, decay, or feedback-based parameter tuning.
- Multi-GPU and multi-node expert scheduling are not implemented for Mixtral.
- Quantization is evaluated mainly for throughput; model quality effects are not
  systematically measured.

## Notes

The default `SAFE_MIXTRAL_PERCENT` in `flexllmgen/mixtral_new.py` is:

```text
0 0 100 0 100 0
```

This keeps weights on disk, KV cache on GPU, and activations on GPU. For better
performance, adjust `--percent`, batch size, and the number of micro-batches
according to available GPU memory, CPU memory, and SSD bandwidth.
