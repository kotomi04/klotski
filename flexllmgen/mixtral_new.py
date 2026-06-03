"""Basic Mixtral MoE inference with FlexLLMGen-style offloading.

This module is intentionally conservative: it implements a no-overlap baseline
for Mixtral-8x7B/8x22B that mirrors flex_opt.py's synchronous schedule. The MoE
layer loads the router first, computes top-k routing, then loads only the routed
experts. Klotski's expert-aware multi-batch scheduling can be layered on top of
this baseline later.
"""

import argparse
import csv
import json
import os
import threading
import time
from typing import List, Optional, Union

import numpy as np
import torch
from transformers import AutoTokenizer

from flexllmgen.compression import (
    klotski_cache_config,
    klotski_weight_config,
)
from flexllmgen.flex_opt import DUMMY_WEIGHT, Policy, init_weight_list
from flexllmgen.mixtral_config import (
    MixtralConfig,
    download_mixtral_weights,
    get_mixtral_config,
)
from flexllmgen.pytorch_backend import (
    DeviceType,
    TorchDevice,
    TorchDisk,
    TorchMixedDevice,
    TorchTensor,
    fix_recursive_import,
    general_copy,
)
from flexllmgen.timer import timers
from flexllmgen.utils import (
    ExecutionEnv,
    Task,
    ValueHolder,
    array_1d,
    array_2d,
    array_3d,
    str2bool,
    torch_dtype_to_np_dtype,
)

fix_recursive_import()

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DEFAULT_MIXTRAL_WEIGHT_PATH = os.path.join(REPO_ROOT, "mixtral_weights")
DEFAULT_MIXTRAL_OFFLOAD_DIR = os.path.join(REPO_ROOT, "mixtral_offload_dir")
SAFE_MIXTRAL_PERCENT = [0, 0, 100, 0, 100, 0]


class _CopyCompletion:
    def __init__(self, count):
        self.remaining = count
        self.lock = threading.Lock()
        self.done = threading.Event()
        if count == 0:
            self.done.set()

    def copy_done(self):
        with self.lock:
            self.remaining -= 1
            if self.remaining <= 0:
                self.done.set()

    def is_set(self):
        return self.done.is_set()


def _pad_token_id(config):
    return getattr(config, "pad_token_id", 0)


def _eos_token_id(config):
    return getattr(config, "eos_token_id", 2)


def _is_dummy_path(path):
    return DUMMY_WEIGHT in os.path.abspath(os.path.expanduser(path))


def _hf_mixtral_name(name):
    if "/" in name:
        return name
    name_l = name.lower()
    if "8x7b" in name_l:
        return ("mistralai/Mixtral-8x7B-Instruct-v0.1"
                if "instruct" in name_l else "mistralai/Mixtral-8x7B-v0.1")
    if "8x22b" in name_l:
        return ("mistralai/Mixtral-8x22B-Instruct-v0.1"
                if "instruct" in name_l else "mistralai/Mixtral-8x22B-v0.1")
    return name


def _dummy_mixtral_config(name, prompt_len, gen_len):
    return get_mixtral_config(
        name,
        num_hidden_layers=2,
        max_seq_len=max(64, prompt_len + gen_len),
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=256,
        num_local_experts=4,
        num_experts_per_tok=2,
        vocab_size=32000,
        pad_token_id=0,
        eos_token_id=2,
    )


class MixtralInputEmbed:
    def __init__(self, config, env, policy):
        self.config = config
        self.env = env
        self.policy = policy
        self.compute = env.gpu
        self.weight_load_dst = (
            self.compute.compressed_device if policy.compress_weight else self.compute)

    def set_task(self, task):
        self.task = task

    def init_weight(self, weight_home, path):
        weight_specs = [
            ((self.config.vocab_size, self.config.hidden_size),
             self.config.dtype, os.path.join(path, "embed_tokens.weight")),
        ]
        weight_home.store(init_weight_list(weight_specs, self.policy, self.env))

    def load_weight(self, weight_home, weight_read_buf, k):
        if k == 0:
            (w_token,) = weight_home.val
            weight_read_buf.store((w_token.smart_copy(self.weight_load_dst),))

    def init_cache_one_gpu_batch(self, cache_home):
        pass

    def load_cache(self, cache_home, cache_read_buf, i):
        pass

    def store_cache(self, cache_home, cache_write_buf, i):
        pass

    def forward(self, hidden, cache_read_buf, weight_read_buf, attention_mask,
                cache_write_buf, i, k):
        h = hidden.val
        pop_batch_id = getattr(
            self, "weight_pop_batch_id", self.policy.num_gpu_batches - 1)
        if k == pop_batch_id:
            ((w_token, donate_w),) = weight_read_buf.pop()
        else:
            ((w_token, donate_w),) = weight_read_buf.val
            donate_w = False

        hidden.val = self.compute.mixtral_input_embed(h, w_token, [True])
        if donate_w:
            w_token.delete()


class MixtralOutputEmbed:
    def __init__(self, config, env, policy):
        self.config = config
        self.env = env
        self.policy = policy
        self.compute = env.gpu
        self.weight_load_dst = (
            self.compute.compressed_device if policy.compress_weight else self.compute)

    def set_task(self, task):
        self.task = task

    def init_weight(self, weight_home, path):
        weight_specs = [
            ((self.config.hidden_size,), self.config.dtype,
             os.path.join(path, "norm.weight")),
            ((self.config.vocab_size, self.config.hidden_size), self.config.dtype,
             os.path.join(path, "lm_head.weight")),
        ]
        weight_home.store(init_weight_list(weight_specs, self.policy, self.env))

    def load_weight(self, weight_home, weight_read_buf, k):
        if k == 0:
            w_norm, w_lm_head = weight_home.val
            weight_read_buf.store((
                w_norm.smart_copy(self.compute),
                w_lm_head.smart_copy(self.weight_load_dst),
            ))

    def init_cache_one_gpu_batch(self, cache_home):
        pass

    def load_cache(self, cache_home, cache_read_buf, i):
        pass

    def store_cache(self, cache_home, cache_write_buf, i):
        pass

    def forward(self, hidden, cache_read_buf, weight_read_buf, attention_mask,
                cache_write_buf, i, k):
        h = hidden.val
        pop_batch_id = getattr(
            self, "weight_pop_batch_id", self.policy.num_gpu_batches - 1)
        if k == pop_batch_id:
            (w_norm, donate_norm), (w_lm_head, donate_lm) = weight_read_buf.pop()
        else:
            (w_norm, _), (w_lm_head, _) = weight_read_buf.val
            donate_norm = donate_lm = False

        hidden.val = self.compute.mixtral_output_embed(
            h, w_norm, w_lm_head, [True], self.task.do_sample,
            self.task.temperature, self.config.rms_norm_eps)
        if donate_norm:
            w_norm.delete()
        if donate_lm:
            w_lm_head.delete()


class MixtralAttention:
    def __init__(self, config, env, policy, layer_id):
        self.config = config
        self.env = env
        self.policy = policy
        self.layer_id = layer_id
        self.compute = env.gpu
        self.weight_load_dst = (
            self.compute.compressed_device if policy.compress_weight else self.compute)

    def set_task(self, task):
        self.task = task

    def init_weight(self, weight_home, path):
        h = self.config.hidden_size
        head_dim = self.config.head_dim
        kv = self.config.num_key_value_heads * head_dim
        prefix = os.path.join(path, f"layers.{self.layer_id}")
        weight_specs = [
            ((h, h), self.config.dtype, prefix + ".self_attn.q_proj.weight"),
            ((kv, h), self.config.dtype, prefix + ".self_attn.k_proj.weight"),
            ((kv, h), self.config.dtype, prefix + ".self_attn.v_proj.weight"),
            ((h, h), self.config.dtype, prefix + ".self_attn.o_proj.weight"),
            ((h,), self.config.dtype, prefix + ".input_layernorm.weight"),
        ]
        weight_home.store(init_weight_list(weight_specs, self.policy, self.env))

    def load_weight(self, weight_home, weight_read_buf, k):
        if k == 0:
            if hasattr(self, "consume_async_attention"):
                copied = self.consume_async_attention(
                    self.current_token_step, self.layer_id)
                if copied is not None:
                    weight_read_buf.store(tuple(copied))
                    return
            w_q, w_k, w_v, w_o, w_norm = weight_home.val
            weight_read_buf.store((
                w_q.smart_copy(self.weight_load_dst),
                w_k.smart_copy(self.weight_load_dst),
                w_v.smart_copy(self.weight_load_dst),
                w_o.smart_copy(self.weight_load_dst),
                w_norm.smart_copy(self.compute),
            ))

    def init_cache_one_gpu_batch(self, cache_home):
        if self.policy.cache_gpu_percent == 100:
            device = self.env.gpu
        elif self.policy.cache_cpu_percent == 100:
            device = self.env.cpu
        elif self.policy.cache_disk_percent == 100:
            device = self.env.disk
        else:
            device = self.env.mixed

        if self.policy.compress_cache:
            assert device.device_type != DeviceType.MIXED
            device = device.compressed_device

        cache_home.store(device.init_cache_one_gpu_batch(
            self.config, self.task, self.policy))

    def load_cache(self, cache_home, cache_read_buf, i):
        if i == 0:
            return

        k_home, v_home = cache_home.val
        dst = self.compute.compressed_device if self.policy.compress_cache else self.compute
        indices = (
            slice(0, self.task.prompt_len + i),
            slice(0, k_home.shape[1]),
        )
        cache_read_buf.store((
            k_home.smart_copy(dst, indices),
            v_home.smart_copy(dst, indices),
        ))

    def store_cache(self, cache_home, cache_write_buf, i):
        k_home, v_home = cache_home.val
        k_new, v_new = cache_write_buf.pop()

        if i == self.task.gen_len - 1:
            return

        if i == 0:
            indices = (slice(0, k_new.shape[0]), slice(0, k_new.shape[1]))
        else:
            pos = self.task.prompt_len + i
            indices = (
                slice(pos - k_new.shape[0], pos),
                slice(0, k_new.shape[1]),
            )

        general_copy(k_home, indices, k_new, None)
        general_copy(v_home, indices, v_new, None)

    def forward(self, hidden, cache_read_buf, weight_read_buf, attention_mask,
                cache_write_buf, i, k):
        h = hidden.val
        pop_batch_id = getattr(
            self, "weight_pop_batch_id", self.policy.num_gpu_batches - 1)
        if k == pop_batch_id:
            ((w_q, dq), (w_k, dk), (w_v, dv), (w_o, do),
             (w_norm, dn)) = weight_read_buf.pop()
        else:
            ((w_q, _), (w_k, _), (w_v, _), (w_o, _),
             (w_norm, _)) = weight_read_buf.val
            dq = dk = dv = do = dn = False

        mask, donate_mask = attention_mask.val.smart_copy(self.compute)
        if i == 0:
            h, k_new, v_new = self.compute.mixtral_attention(
                h, mask, w_q, w_k, w_v, w_o, w_norm,
                self.config.num_attention_heads, self.config.num_key_value_heads,
                self.config.rope_theta, [True, donate_mask],
                self.policy.compress_cache, self.policy.comp_cache_config,
                self.config.rms_norm_eps)
        else:
            (k_cache, dkc), (v_cache, dvc) = cache_read_buf.pop()
            h, k_new, v_new = self.compute.mixtral_attention_gen(
                h, mask, w_q, w_k, w_v, w_o, w_norm,
                self.config.num_attention_heads, self.config.num_key_value_heads,
                self.config.rope_theta, k_cache, v_cache,
                [True, donate_mask], self.policy.compress_cache,
                self.policy.comp_cache_config, self.config.rms_norm_eps)
            if dkc:
                k_cache.delete()
            if dvc:
                v_cache.delete()

        cache_write_buf.store((k_new, v_new))
        hidden.val = h
        for tensor, donate in ((w_q, dq), (w_k, dk), (w_v, dv), (w_o, do), (w_norm, dn)):
            if donate:
                tensor.delete()


class MixtralMoE:
    def __init__(self, config, env, policy, layer_id):
        self.config = config
        self.env = env
        self.policy = policy
        self.layer_id = layer_id
        self.compute = env.gpu
        self.weight_load_dst = (
            self.compute.compressed_device if policy.compress_weight else self.compute)

    def set_task(self, task):
        self.task = task

    def init_weight(self, weight_home, path):
        self.weight_home = weight_home
        h = self.config.hidden_size
        f = self.config.intermediate_size
        prefix = os.path.join(path, f"layers.{self.layer_id}")
        specs = [
            ((h,), self.config.dtype, prefix + ".post_attention_layernorm.weight"),
            ((self.config.num_local_experts, h), self.config.dtype,
             prefix + ".block_sparse_moe.gate.weight"),
        ]
        for e in range(self.config.num_local_experts):
            expert = prefix + f".block_sparse_moe.experts.{e}"
            specs.extend([
                ((f, h), self.config.dtype, expert + ".w1.weight"),
                ((h, f), self.config.dtype, expert + ".w2.weight"),
                ((f, h), self.config.dtype, expert + ".w3.weight"),
            ])
        weight_home.store(init_weight_list(specs, self.policy, self.env))

    def load_weight(self, weight_home, weight_read_buf, k):
        if k != 0:
            return
        if hasattr(self, "consume_async_moe_header"):
            copied = self.consume_async_moe_header(
                self.current_token_step, self.layer_id)
            if copied is not None:
                self.weight_home = weight_home
                weight_read_buf.store(tuple(copied))
                return
        weights = weight_home.val
        self.weight_home = weight_home
        copied = [
            weights[0].smart_copy(self.compute),
            weights[1].smart_copy(self.weight_load_dst),
        ]
        weight_read_buf.store(tuple(copied))

    def _sync_expert_copies(self):
        self.env.disk.synchronize()
        torch.cuda.synchronize()

    def _copy_weight_to_device(self, weight, dst, sync=True, stream=None):
        if weight.device == dst:
            return weight, False

        if (weight.device.device_type == DeviceType.CPU and
                dst.device_type == DeviceType.CUDA):
            ret = dst.allocate(
                weight.shape, torch_dtype_to_np_dtype[weight.dtype])
            copy_stream = stream or torch.cuda.current_stream()
            with torch.cuda.stream(copy_stream):
                src = weight.data
                if not src.is_pinned():
                    src = src.pin_memory()
                ret.data.copy_(src, non_blocking=True)
            if sync and stream is not None:
                torch.cuda.current_stream().wait_stream(stream)
            return ret, True

        ret, donate = weight.smart_copy(dst)
        if sync and stream is not None:
            torch.cuda.current_stream().wait_stream(stream)
        return ret, donate

    def _copy_weight_to_dst(self, weight, sync=True, stream=None):
        return self._copy_weight_to_device(
            weight, self.weight_load_dst, sync=sync, stream=stream)

    def _load_routed_experts(self, expert_ids, sync=True, stream=None):
        weights = self.weight_home.val
        copied = {}
        for expert_id in expert_ids:
            base = 2 + expert_id * 3
            copied[expert_id] = (
                self._copy_weight_to_dst(weights[base], sync=sync, stream=stream),
                self._copy_weight_to_dst(weights[base + 1], sync=sync, stream=stream),
                self._copy_weight_to_dst(weights[base + 2], sync=sync, stream=stream),
            )
        if copied and sync:
            self._sync_expert_copies()
        return copied

    def _prefetch_hot_experts(self, i, gpu_batch_ids, already_loaded=None):
        if not getattr(self, "hot_expert_prefetch", False):
            return {}
        routed_experts = {}
        if hasattr(self, "consume_async_hot_experts"):
            routed_experts = self.consume_async_hot_experts(
                i, self.layer_id, gpu_batch_ids)
        if routed_experts:
            already_loaded = {**(already_loaded or {}), **routed_experts}

        hot_ids = self.predict_hot_experts(i, self.layer_id, gpu_batch_ids)
        if not hot_ids:
            return routed_experts
        already_loaded = already_loaded or {}
        hot_ids = [x for x in hot_ids if x not in already_loaded]
        if not hot_ids:
            return routed_experts
        phase = "prefill" if i == 0 else "decode"
        timers(f"moe_{phase}_hot_expert_prefetch").start()
        copied = self._load_routed_experts(hot_ids, sync=True)
        timers(f"moe_{phase}_hot_expert_prefetch").stop()
        routed_experts.update(copied)
        return routed_experts

    def _launch_next_hot_expert_prefetch(self, i, gpu_batch_ids):
        if not getattr(self, "hot_expert_prefetch", False):
            return
        if not hasattr(self, "launch_async_hot_experts"):
            return
        next_layer_id = self.layer_id + 1
        if next_layer_id >= self.config.num_hidden_layers:
            return
        self.launch_async_hot_experts(i, next_layer_id, gpu_batch_ids)

    def _order_experts(self, expert_ids, routed_experts):
        expert_ids = sorted(int(x) for x in expert_ids)
        if not getattr(self, "adjust_expert_order", False):
            return expert_ids

        actual = set(expert_ids)
        hot_first = [int(x) for x in routed_experts if int(x) in actual]
        hot_seen = set(hot_first)
        remaining = [x for x in expert_ids if x not in hot_seen]
        return hot_first + remaining

    def _launch_missing_experts(self, expert_ids):
        if not expert_ids:
            return {}, {}
        if not (getattr(self, "hot_expert_prefetch", False) or
                getattr(self, "adjust_expert_order", False)):
            return self._load_routed_experts(expert_ids), {}

        copied = {}
        events = {}
        for expert_id in sorted(int(x) for x in expert_ids):
            stream = self._missing_expert_prefetch_stream(expert_id)
            if getattr(self, "adjust_expert_order", False):
                copied_one, ready = self._launch_missing_expert_for_completion_order(
                    expert_id, stream)
                copied.update(copied_one)
                events[expert_id] = ready
            else:
                copied.update(self._load_routed_experts(
                    [expert_id], sync=False, stream=stream))
                event = torch.cuda.Event()
                event.record(stream)
                events[expert_id] = {"cuda_event": event, "disk_completion": None}
        return copied, events

    def _fetch_missing_experts_sync_all(self, expert_ids):
        if not expert_ids:
            return {}, {}

        stream = torch.cuda.Stream()
        copied = self._load_routed_experts(expert_ids, sync=False, stream=stream)
        self.env.disk.synchronize()
        stream.synchronize()
        return copied, {}

    def _launch_missing_expert_for_completion_order(self, expert_id, stream):
        weights = self.weight_home.val
        base = 2 + expert_id * 3
        expert_weights = weights[base:base + 3]
        disk_copy_count = sum(
            int(w.device.device_type == DeviceType.DISK and
                w.device != self.weight_load_dst)
            for w in expert_weights)
        disk_completion = _CopyCompletion(disk_copy_count)
        copied = []
        has_stream_copy = False

        for weight in expert_weights:
            if (weight.device.device_type == DeviceType.DISK and
                    weight.device != self.weight_load_dst):
                ret = self.weight_load_dst.allocate(
                    weight.shape, torch_dtype_to_np_dtype[weight.dtype])
                weight.device.submit_copy(ret, None, weight, None, disk_completion)
                copied.append((ret, True))
            else:
                ret, donate = self._copy_weight_to_dst(
                    weight, sync=False, stream=stream)
                copied.append((ret, donate))
                has_stream_copy = has_stream_copy or donate

        cuda_event = None
        if has_stream_copy:
            cuda_event = torch.cuda.Event()
            cuda_event.record(stream)
        return {expert_id: tuple(copied)}, {
            "cuda_event": cuda_event,
            "disk_completion": disk_completion,
        }

    def _expert_ready(self, expert_id, expert_events):
        ready = expert_events.get(int(expert_id))
        if ready is None:
            return True
        if isinstance(ready, torch.cuda.Event):
            return ready.query()
        cuda_event = ready.get("cuda_event")
        disk_completion = ready.get("disk_completion")
        if cuda_event is not None and not cuda_event.query():
            return False
        if disk_completion is not None and not disk_completion.is_set():
            return False
        return True

    def _wait_until_any_expert_ready(self, phase, expert_ids, expert_events):
        pending = [int(x) for x in expert_ids]
        timers(f"moe_{phase}_missing_expert_wait").start()
        while True:
            ready = [x for x in pending if self._expert_ready(x, expert_events)]
            if ready:
                timers(f"moe_{phase}_missing_expert_wait").stop()
                return ready
            time.sleep(0.0005)

    def _wait_expert_ready(self, phase, expert_id, expert_events):
        event = expert_events.get(int(expert_id))
        if event is None:
            return
        timers(f"moe_{phase}_missing_expert_wait").start()
        if isinstance(event, torch.cuda.Event):
            self.env.disk.synchronize()
            torch.cuda.current_stream().wait_event(event)
        else:
            disk_completion = event.get("disk_completion")
            while disk_completion is not None and not disk_completion.is_set():
                time.sleep(0.0005)
            cuda_event = event.get("cuda_event")
            if cuda_event is not None:
                torch.cuda.current_stream().wait_event(cuda_event)
        timers(f"moe_{phase}_missing_expert_wait").stop()

    def _max_inflight_missing_experts(self):
        return max(1, int(getattr(
            self, "missing_expert_prefetch_window", 1)))

    def _missing_expert_prefetch_stream(self, expert_id):
        streams = getattr(self, "missing_expert_prefetch_streams", None)
        if not streams:
            return self.expert_prefetch_stream
        return streams[int(expert_id) % len(streams)]

    def _start_missing_expert_queue(self, phase, pending_missing, routed_experts):
        pending_missing = [int(x) for x in pending_missing]
        state = {
            "pending_missing": pending_missing,
            "in_flight": [],
            "expert_events": {},
        }
        self._launch_more_missing_experts(phase, state, routed_experts)
        return state

    def _launch_more_missing_experts(self, phase, state, routed_experts):
        pending_missing = state["pending_missing"]
        in_flight = state["in_flight"]
        expert_events = state["expert_events"]
        while (pending_missing and
               len(in_flight) < self._max_inflight_missing_experts()):
            expert_id = pending_missing.pop(0)
            timers(f"moe_{phase}_expert_load").start()
            torch.cuda.empty_cache()
            copied, events = self._launch_missing_experts([expert_id])
            routed_experts.update(copied)
            expert_events.update(events)
            timers(f"moe_{phase}_expert_load").stop()
            in_flight.append(expert_id)

    def _drain_missing_expert_queue(
            self, phase, state, routed_experts, compute_one_expert):
        in_flight = state["in_flight"]
        expert_events = state["expert_events"]
        while in_flight:
            ready_ids = [
                x for x in in_flight
                if self._expert_ready(x, expert_events)
            ]
            if not ready_ids:
                ready_ids = self._wait_until_any_expert_ready(
                    phase, in_flight, expert_events)
            for expert_id in ready_ids:
                if expert_id not in in_flight:
                    continue
                compute_one_expert(expert_id)
                in_flight.remove(expert_id)
                self._launch_more_missing_experts(
                    phase, state, routed_experts)

    def _compute_missing_experts_by_completion_order(
            self, phase, pending_missing, routed_experts, compute_one_expert):
        state = self._start_missing_expert_queue(
            phase, pending_missing, routed_experts)
        self._drain_missing_expert_queue(
            phase, state, routed_experts, compute_one_expert)

    def init_cache_one_gpu_batch(self, cache_home):
        pass

    def load_cache(self, cache_home, cache_read_buf, i):
        pass

    def store_cache(self, cache_home, cache_write_buf, i):
        pass

    def forward(self, hidden, cache_read_buf, weight_read_buf, attention_mask,
                cache_write_buf, i, k):
        phase = "prefill" if i == 0 else "decode"
        h = hidden.val
        pop_batch_id = getattr(
            self, "weight_pop_batch_id", self.policy.num_gpu_batches - 1)
        if k == pop_batch_id:
            copied = weight_read_buf.pop()
        else:
            copied = weight_read_buf.val

        w_norm, dn = copied[0]
        w_gate, dg = copied[1]
        if k != pop_batch_id:
            dn = dg = False

        residual = h.data
        routed_experts = self._prefetch_hot_experts(i, [k])
        timers(f"moe_{phase}_gate").start(self.sync)
        normed = self.compute._rms_norm(h.data, w_norm.data, self.config.rms_norm_eps)
        normed_tensor = TorchTensor.create_from_torch(normed, self.compute)
        routing_weights, selected_experts = self.compute.mixtral_gate(
            normed_tensor, w_gate, self.config.num_experts_per_tok, [False])
        timers(f"moe_{phase}_gate").stop(self.sync)
        if getattr(self, "collect_expert_trace", False):
            self.record_expert_selection(
                i, self.layer_id, k, selected_experts.data.detach().cpu().numpy())

        expert_ids = sorted(int(x) for x in torch.unique(selected_experts.data).detach().cpu().tolist())
        if getattr(self, "hot_expert_prefetch", False) and self.layer_id > 0:
            self.record_hot_prefetch_result(
                phase, self.layer_id, routed_experts, expert_ids)
        unused_prefetched = set(routed_experts) - set(expert_ids)
        for expert_id in list(unused_prefetched):
            for tensor, donate in routed_experts[expert_id]:
                if donate:
                    tensor.delete()
            del routed_experts[expert_id]
        if unused_prefetched:
            torch.cuda.empty_cache()
        missing_expert_ids = [x for x in expert_ids if x not in routed_experts]
        if getattr(self, "adjust_expert_order", False):
            expert_events = {}
        else:
            timers(f"moe_{phase}_expert_load").start()
            missing_experts, expert_events = self._fetch_missing_experts_sync_all(missing_expert_ids)
            routed_experts.update(missing_experts)
            timers(f"moe_{phase}_expert_load").stop()
        expert_ids = self._order_experts(expert_ids, routed_experts)

        flat_hidden = normed.reshape(-1, normed.shape[-1])
        flat_experts = selected_experts.data.reshape(-1, self.config.num_experts_per_tok)
        flat_weights = routing_weights.data.reshape(-1, self.config.num_experts_per_tok)
        out = torch.zeros_like(flat_hidden)

        timers(f"moe_{phase}_expert_compute").start(self.sync_compute_stream)

        def compute_one_expert(expert_id):
            expert_id = int(expert_id)
            mask = flat_experts == expert_id
            if not mask.any():
                return
            token_idx, slot_idx = torch.where(mask)
            expert_in = flat_hidden[token_idx]
            (w1, d1), (w2, d2), (w3, d3) = routed_experts[expert_id]
            expert_out = self.compute.mixtral_expert(
                TorchTensor.create_from_torch(expert_in, self.compute),
                w1, w2, w3, [True]).data
            out[token_idx] += (
                expert_out *
                flat_weights[token_idx, slot_idx].to(expert_out.dtype).unsqueeze(-1)
            )

            for tensor, donate in ((w1, d1), (w2, d2), (w3, d3)):
                if donate:
                    tensor.delete()

        if getattr(self, "adjust_expert_order", False):
            ready_experts = [
                expert_id for expert_id in expert_ids
                if expert_id in routed_experts
            ]
            pending_missing = [
                expert_id for expert_id in expert_ids
                if expert_id not in routed_experts
            ]
            missing_state = self._start_missing_expert_queue(
                phase, pending_missing, routed_experts)
            for expert_id in ready_experts:
                compute_one_expert(expert_id)
            self._drain_missing_expert_queue(
                phase, missing_state, routed_experts, compute_one_expert)
        else:
            for expert_id in expert_ids:
                self._wait_expert_ready(phase, expert_id, expert_events)
                compute_one_expert(expert_id)
        timers(f"moe_{phase}_expert_compute").stop(self.sync_compute_stream)

        out = out.view_as(normed)
        out.add_(residual)
        hidden.val = TorchTensor.create_from_torch(out, self.compute)

        h.delete()
        routing_weights.delete()
        selected_experts.delete()
        normed_tensor.delete()
        for tensor, donate in ((w_norm, dn), (w_gate, dg)):
            if donate:
                tensor.delete()

    def begin_multi_gate_block(self, hiddens, weight_read_buf, i, gpu_batch_ids=None):
        phase = "prefill" if i == 0 else "decode"
        copied = weight_read_buf.pop()
        w_norm, dn = copied[0]
        w_gate, dg = copied[1]

        gpu_batch_ids = (
            list(range(len(hiddens))) if gpu_batch_ids is None
            else [int(x) for x in gpu_batch_ids])
        states = []
        all_expert_ids = set()
        routed_experts = self._prefetch_hot_experts(i, gpu_batch_ids)
        timers(f"moe_{phase}_gate").start(self.sync)
        for hidden, gpu_batch_id in zip(hiddens, gpu_batch_ids):
            h = hidden.val
            residual = h.data
            normed = self.compute._rms_norm(h.data, w_norm.data, self.config.rms_norm_eps)
            normed_tensor = TorchTensor.create_from_torch(normed, self.compute)
            routing_weights, selected_experts = self.compute.mixtral_gate(
                normed_tensor, w_gate, self.config.num_experts_per_tok, [False])
            if getattr(self, "collect_expert_trace", False):
                self.record_expert_selection(
                    i, self.layer_id, gpu_batch_id,
                    selected_experts.data.detach().cpu().numpy())
            expert_ids = torch.unique(selected_experts.data).detach().cpu().tolist()
            all_expert_ids.update(int(x) for x in expert_ids)
            states.append({
                "holder": hidden,
                "input": h,
                "residual": residual,
                "normed": normed,
                "normed_tensor": normed_tensor,
                "routing_weights": routing_weights,
                "selected_experts": selected_experts,
                "out": torch.zeros_like(normed.reshape(-1, normed.shape[-1])),
            })
        timers(f"moe_{phase}_gate").stop(self.sync)

        expert_ids = sorted(all_expert_ids)
        if getattr(self, "hot_expert_prefetch", False) and self.layer_id > 0:
            self.record_hot_prefetch_result(
                phase, self.layer_id, routed_experts, expert_ids)
        unused_prefetched = set(routed_experts) - set(expert_ids)
        for expert_id in list(unused_prefetched):
            for tensor, donate in routed_experts[expert_id]:
                if donate:
                    tensor.delete()
            del routed_experts[expert_id]
        if unused_prefetched:
            torch.cuda.empty_cache()
        return {
            "phase": phase,
            "states": states,
            "expert_ids": expert_ids,
            "routed_experts": routed_experts,
            "header": (w_norm, dn, w_gate, dg),
        }

    def finish_multi_expert_block(self, gate_ctx):
        phase = gate_ctx["phase"]
        states = gate_ctx["states"]
        expert_ids = gate_ctx["expert_ids"]
        routed_experts = gate_ctx["routed_experts"]
        w_norm, dn, w_gate, dg = gate_ctx["header"]

        missing_expert_ids = [x for x in expert_ids if x not in routed_experts]
        if getattr(self, "adjust_expert_order", False):
            expert_events = {}
        else:
            timers(f"moe_{phase}_expert_load").start()
            missing_experts, expert_events = self._fetch_missing_experts_sync_all(missing_expert_ids)
            routed_experts.update(missing_experts)
            timers(f"moe_{phase}_expert_load").stop()
        expert_ids = self._order_experts(expert_ids, routed_experts)

        timers(f"moe_{phase}_expert_compute").start(self.sync_compute_stream)
        computed_experts = set()

        def compute_one_expert(expert_id):
            expert_id = int(expert_id)
            (w1, _), (w2, _), (w3, _) = routed_experts[expert_id]
            for state in states:
                flat_hidden = state["normed"].reshape(-1, state["normed"].shape[-1])
                flat_experts = state["selected_experts"].data.reshape(
                    -1, self.config.num_experts_per_tok)
                flat_weights = state["routing_weights"].data.reshape(
                    -1, self.config.num_experts_per_tok)
                mask = flat_experts == expert_id
                if not mask.any():
                    continue
                token_idx, slot_idx = torch.where(mask)
                expert_in = flat_hidden[token_idx]
                expert_out = self.compute.mixtral_expert(
                    TorchTensor.create_from_torch(expert_in, self.compute),
                    w1, w2, w3, [True]).data
                state["out"][token_idx] += (
                    expert_out *
                    flat_weights[token_idx, slot_idx].to(expert_out.dtype).unsqueeze(-1)
                )

            for tensor, donate in routed_experts[expert_id]:
                if donate:
                    tensor.delete()
            computed_experts.add(expert_id)

        if getattr(self, "adjust_expert_order", False):
            ready_experts = [
                expert_id for expert_id in expert_ids
                if expert_id in routed_experts
            ]
            pending_missing = [
                expert_id for expert_id in expert_ids
                if expert_id not in routed_experts
            ]
            missing_state = self._start_missing_expert_queue(
                phase, pending_missing, routed_experts)
            for expert_id in ready_experts:
                compute_one_expert(expert_id)
            self._drain_missing_expert_queue(
                phase, missing_state, routed_experts, compute_one_expert)
        else:
            for expert_id in expert_ids:
                self._wait_expert_ready(phase, expert_id, expert_events)
                compute_one_expert(expert_id)
        timers(f"moe_{phase}_expert_compute").stop(self.sync_compute_stream)

        for state in states:
            out = state["out"].view_as(state["normed"])
            out.add_(state["residual"])
            state["holder"].val = TorchTensor.create_from_torch(out, self.compute)
            state["input"].delete()
            state["routing_weights"].delete()
            state["selected_experts"].delete()
            state["normed_tensor"].delete()

        for tensor, donate in ((w_norm, dn), (w_gate, dg)):
            if donate:
                tensor.delete()

    def forward_multi(self, hiddens, weight_read_buf, i):
        gate_ctx = self.begin_multi_gate_block(
            hiddens, weight_read_buf, i, range(len(hiddens)))
        self.finish_multi_expert_block(gate_ctx)

    def sync(self):
        self.env.disk.synchronize()
        torch.cuda.synchronize()

    def sync_compute_stream(self):
        torch.cuda.current_stream().synchronize()


class MixtralLM:
    def __init__(self,
                 config: Union[str, MixtralConfig],
                 env: ExecutionEnv,
                 path: str,
                 policy: Policy):
        if isinstance(config, str):
            config = get_mixtral_config(config)
        self.config = config
        self.env = env
        self.path = path
        self.policy = policy
        self.num_gpu_batches = policy.num_gpu_batches

        self.layers = [MixtralInputEmbed(config, env, policy)]
        for i in range(config.num_hidden_layers):
            self.layers.append(MixtralAttention(config, env, policy, i))
            self.layers.append(MixtralMoE(config, env, policy, i))
        self.layers.append(MixtralOutputEmbed(config, env, policy))
        self.num_layers = len(self.layers)

        if self.policy.act_gpu_percent == 100:
            self.act_home = self.env.gpu
        elif self.policy.act_cpu_percent == 100:
            self.act_home = self.env.cpu
        elif self.policy.act_disk_percent == 100:
            self.act_home = self.env.disk
        else:
            raise NotImplementedError("Mixed activation placement is not implemented")

        self.cache_home = array_2d(self.num_layers, self.num_gpu_batches, ValueHolder)
        self.cache_read_buf = array_2d(self.num_layers, self.num_gpu_batches, ValueHolder)
        self.cache_write_buf = array_2d(self.num_layers, self.num_gpu_batches, ValueHolder)
        self.weight_read_buf = array_1d(self.num_layers, ValueHolder)
        self.attention_mask = array_1d(self.num_gpu_batches, ValueHolder)

        self.task = None
        self.collect_expert_correlation = False
        self.expert_correlation_output = None
        self.expert_correlation_csv = None
        self.expert_selection_trace = {}
        self.hot_expert_prefetch = False
        self.hot_expert_k = None
        self.expert_correlation_input = None
        self.runtime_expert_correlation = None
        self.hot_prefetch_stats = self._new_hot_prefetch_stats()
        self.hot_prefetch_layer_stats = self._new_hot_prefetch_layer_stats()
        self.adjust_expert_order = False
        self.zigzag_block_schedule = False
        self.async_hot_expert_buf = {}
        self.async_moe_header_buf = {}
        self.async_attention_buf = {}
        self.async_hot_expert_leak_count = 0
        self.zigzag_attention_prefetch_min_free_bytes = 2 * 1024**3
        self.zigzag_attention_prefetch_skipped = 0
        self.compute_stream = torch.cuda.current_stream()
        self.expert_prefetch_stream = torch.cuda.Stream()
        self.non_expert_prefetch_stream = torch.cuda.Stream()
        self.missing_expert_prefetch_window = 4
        self.missing_expert_prefetch_streams = [
            torch.cuda.Stream()
            for _ in range(self.missing_expert_prefetch_window)
        ]
        self.init_all_weights()

    @staticmethod
    def _new_hot_prefetch_stats():
        return {
            "prefill": {
                "calls": 0,
                "predicted_experts": 0,
                "used_experts": 0,
                "hit_experts": 0,
                "exact_matches": 0,
            },
            "decode": {
                "calls": 0,
                "predicted_experts": 0,
                "used_experts": 0,
                "hit_experts": 0,
                "exact_matches": 0,
            },
        }

    def _new_hot_prefetch_layer_stats(self):
        return {
            phase: {
                layer_id: {
                    expert_id: {
                        "predicted": 0,
                        "used": 0,
                        "hit": 0,
                    }
                    for expert_id in range(self.config.num_local_experts)
                }
                for layer_id in range(self.config.num_hidden_layers)
            }
            for phase in ("prefill", "decode")
        }

    def _init_expert_correlation_trace(self, enabled, output_path, csv_path):
        self.collect_expert_correlation = enabled
        self.expert_correlation_output = output_path
        self.expert_correlation_csv = csv_path
        self.expert_selection_trace = {}

    def _init_hot_expert_prefetch(self, enabled, input_path, hot_expert_k):
        self.hot_expert_prefetch = enabled
        self.hot_expert_k = hot_expert_k or self.config.num_experts_per_tok
        self.expert_correlation_input = input_path
        self.runtime_expert_correlation = self._load_expert_correlation(input_path)

    def _load_expert_correlation(self, path):
        num_layers = self.config.num_hidden_layers
        num_experts = self.config.num_local_experts
        corr = np.zeros((max(num_layers - 1, 0), num_experts, num_experts),
                        dtype=np.int64)
        if not path:
            return corr

        with open(os.path.abspath(os.path.expanduser(path))) as fin:
            payload = json.load(fin)
        table = payload.get("corr", {})
        for layer_id, layer_table in table.items():
            layer_id = int(layer_id)
            if layer_id < 0 or layer_id >= corr.shape[0]:
                continue
            for src, row in layer_table.items():
                src = int(src)
                if src < 0 or src >= num_experts:
                    continue
                for dst, count in row.items():
                    dst = int(dst)
                    if 0 <= dst < num_experts:
                        corr[layer_id, src, dst] = int(count)
        return corr

    def set_task(self, task):
        self.task = task
        for layer in self.layers:
            layer.set_task(task)
            if isinstance(layer, MixtralMoE):
                layer.collect_expert_trace = (
                    self.collect_expert_correlation or self.hot_expert_prefetch)
                layer.record_expert_selection = self.record_expert_selection
                layer.record_hot_prefetch_result = self.record_hot_prefetch_result
                layer.hot_expert_prefetch = self.hot_expert_prefetch
                layer.predict_hot_experts = self.predict_hot_experts
                layer.adjust_expert_order = self.adjust_expert_order
                layer.expert_prefetch_stream = self.expert_prefetch_stream
                layer.non_expert_prefetch_stream = self.non_expert_prefetch_stream
                layer.missing_expert_prefetch_window = (
                    self.missing_expert_prefetch_window)
                layer.missing_expert_prefetch_streams = (
                    self.missing_expert_prefetch_streams)
                layer.compute_stream = self.compute_stream
                layer.launch_async_hot_experts = self.launch_async_hot_experts
                layer.consume_async_hot_experts = self.consume_async_hot_experts
                layer.consume_async_moe_header = self.consume_async_moe_header
            elif isinstance(layer, MixtralAttention):
                layer.consume_async_attention = self.consume_async_attention

    @staticmethod
    def _async_hot_key(token_step, layer_id, gpu_batch_ids):
        return (token_step, layer_id, tuple(int(x) for x in gpu_batch_ids))

    @staticmethod
    def _async_header_key(token_step, layer_id):
        return (token_step, layer_id)

    @staticmethod
    def _async_attention_key(token_step, layer_id):
        return (token_step, layer_id)

    def launch_attention_moe_prefetch(self, token_step, layer_id, gpu_batch_ids):
        if not self.hot_expert_prefetch:
            return
        self.launch_async_moe_header(token_step, layer_id)
        self.launch_async_hot_experts(token_step, layer_id, gpu_batch_ids)

    def launch_async_moe_header(self, token_step, layer_id):
        key = self._async_header_key(token_step, layer_id)
        if key in self.async_moe_header_buf:
            return
        moe_layer = self.layers[1 + layer_id * 2 + 1]
        weights = moe_layer.weight_home.val
        phase = "prefill" if token_step == 0 else "decode"
        timers(f"moe_{phase}_gate_prefetch").start()
        self.async_moe_header_buf[key] = (
            moe_layer._copy_weight_to_device(
                weights[0], self.env.gpu, sync=False,
                stream=self.non_expert_prefetch_stream),
            moe_layer._copy_weight_to_dst(
                weights[1], sync=False,
                stream=self.non_expert_prefetch_stream),
        )
        timers(f"moe_{phase}_gate_prefetch").stop()

    def consume_async_moe_header(self, token_step, layer_id):
        key = self._async_header_key(token_step, layer_id)
        copied = self.async_moe_header_buf.pop(key, None)
        if copied is None:
            return None
        phase = "prefill" if token_step == 0 else "decode"
        timers(f"moe_{phase}_gate_prefetch_wait").start()
        torch.cuda.current_stream().wait_stream(self.non_expert_prefetch_stream)
        timers(f"moe_{phase}_gate_prefetch_wait").stop()
        return copied

    def _copy_weight_to_device(self, weight, dst, sync=True, stream=None):
        if weight.device == dst:
            return weight, False

        if (weight.device.device_type == DeviceType.CPU and
                dst.device_type == DeviceType.CUDA):
            ret = dst.allocate(
                weight.shape, torch_dtype_to_np_dtype[weight.dtype])
            copy_stream = stream or torch.cuda.current_stream()
            with torch.cuda.stream(copy_stream):
                src = weight.data
                if not src.is_pinned():
                    src = src.pin_memory()
                ret.data.copy_(src, non_blocking=True)
            if sync and stream is not None:
                torch.cuda.current_stream().wait_stream(stream)
            return ret, True

        ret, donate = weight.smart_copy(dst)
        if sync and stream is not None:
            torch.cuda.current_stream().wait_stream(stream)
        return ret, donate

    def launch_async_attention(self, token_step, layer_id):
        if not self.hot_expert_prefetch:
            return
        key = self._async_attention_key(token_step, layer_id)
        if key in self.async_attention_buf:
            return

        attention_layer_idx = 1 + layer_id * 2
        attention_layer = self.layers[attention_layer_idx]
        weights = self.weight_home[attention_layer_idx].val
        phase = "prefill" if token_step == 0 else "decode"
        timers(f"attention_{phase}_weight_prefetch").start()
        self.async_attention_buf[key] = (
            self._copy_weight_to_device(
                weights[0], attention_layer.weight_load_dst, sync=False,
                stream=self.non_expert_prefetch_stream),
            self._copy_weight_to_device(
                weights[1], attention_layer.weight_load_dst, sync=False,
                stream=self.non_expert_prefetch_stream),
            self._copy_weight_to_device(
                weights[2], attention_layer.weight_load_dst, sync=False,
                stream=self.non_expert_prefetch_stream),
            self._copy_weight_to_device(
                weights[3], attention_layer.weight_load_dst, sync=False,
                stream=self.non_expert_prefetch_stream),
            self._copy_weight_to_device(
                weights[4], self.env.gpu, sync=False,
                stream=self.non_expert_prefetch_stream),
        )
        timers(f"attention_{phase}_weight_prefetch").stop()

    def consume_async_attention(self, token_step, layer_id):
        key = self._async_attention_key(token_step, layer_id)
        copied = self.async_attention_buf.pop(key, None)
        if copied is None:
            return None
        phase = "prefill" if token_step == 0 else "decode"
        timers(f"attention_{phase}_weight_prefetch_wait").start()
        self.env.disk.synchronize()
        torch.cuda.current_stream().wait_stream(self.non_expert_prefetch_stream)
        timers(f"attention_{phase}_weight_prefetch_wait").stop()
        return copied

    def launch_async_hot_experts(self, token_step, layer_id, gpu_batch_ids):
        if not self.hot_expert_prefetch:
            return
        hot_ids = self.predict_hot_experts(token_step, layer_id, gpu_batch_ids)
        if not hot_ids:
            return
        key = self._async_hot_key(token_step, layer_id, gpu_batch_ids)
        if key in self.async_hot_expert_buf:
            return

        moe_layer = self.layers[1 + layer_id * 2 + 1]
        phase = "prefill" if token_step == 0 else "decode"
        timers(f"moe_{phase}_hot_expert_prefetch").start()
        self.async_hot_expert_buf[key] = moe_layer._load_routed_experts(
            hot_ids, sync=False, stream=self.expert_prefetch_stream)
        timers(f"moe_{phase}_hot_expert_prefetch").stop()

    def consume_async_hot_experts(self, token_step, layer_id, gpu_batch_ids):
        key = self._async_hot_key(token_step, layer_id, gpu_batch_ids)
        copied = self.async_hot_expert_buf.pop(key, None)
        if not copied:
            return {}
        phase = "prefill" if token_step == 0 else "decode"
        timers(f"moe_{phase}_hot_expert_prefetch_wait").start()
        self.env.disk.synchronize()
        torch.cuda.current_stream().wait_stream(self.expert_prefetch_stream)
        timers(f"moe_{phase}_hot_expert_prefetch_wait").stop()
        return copied

    def record_hot_prefetch_result(self, phase, layer_id, predicted, used):
        if not self.hot_expert_prefetch:
            return
        predicted = set(int(x) for x in predicted)
        used = set(int(x) for x in used)
        hits = predicted & used
        stats = self.hot_prefetch_stats[phase]
        stats["calls"] += 1
        stats["predicted_experts"] += len(predicted)
        stats["used_experts"] += len(used)
        stats["hit_experts"] += len(hits)
        if predicted == used:
            stats["exact_matches"] += 1

        layer_stats = self.hot_prefetch_layer_stats[phase][int(layer_id)]
        for expert_id in predicted:
            layer_stats[expert_id]["predicted"] += 1
        for expert_id in used:
            layer_stats[expert_id]["used"] += 1
        for expert_id in hits:
            layer_stats[expert_id]["hit"] += 1

    def record_expert_selection(self, token_step, layer_id, gpu_batch_id, selected):
        if not (self.collect_expert_correlation or self.hot_expert_prefetch):
            return
        selected = np.asarray(selected, dtype=np.int64)
        if selected.ndim == 2:
            selected = selected[:, None, :]
        self.expert_selection_trace[(token_step, layer_id, gpu_batch_id)] = selected
        if self.hot_expert_prefetch and layer_id > 0:
            prev = self.expert_selection_trace.get((token_step, layer_id - 1, gpu_batch_id))
            if prev is not None:
                self._update_runtime_expert_correlation(layer_id - 1, prev, selected)

    def _update_runtime_expert_correlation(self, transition_layer, prev, cur):
        if self.runtime_expert_correlation is None:
            return
        prev_flat = prev.reshape(-1, prev.shape[-1])
        cur_flat = cur.reshape(-1, cur.shape[-1])
        n = min(prev_flat.shape[0], cur_flat.shape[0])
        for token_idx in range(n):
            for src in prev_flat[token_idx]:
                for dst in cur_flat[token_idx]:
                    self.runtime_expert_correlation[
                        transition_layer, int(src), int(dst)] += 1

    def predict_hot_experts(self, token_step, layer_id, gpu_batch_ids):
        if (not self.hot_expert_prefetch or layer_id == 0 or
                self.runtime_expert_correlation is None):
            return []
        scores = np.zeros((self.config.num_local_experts,), dtype=np.int64)
        for gpu_batch_id in gpu_batch_ids:
            prev = self.expert_selection_trace.get((token_step, layer_id - 1, gpu_batch_id))
            if prev is None:
                continue
            for src in prev.reshape(-1):
                scores += self.runtime_expert_correlation[layer_id - 1, int(src)]
        if not np.any(scores):
            return []
        k = min(self.hot_expert_k, self.config.num_local_experts)
        return np.argsort(scores)[::-1][:k].astype(int).tolist()

    def build_expert_correlation(self):
        num_layers = self.config.num_hidden_layers
        num_experts = self.config.num_local_experts
        corr = np.zeros((max(num_layers - 1, 0), num_experts, num_experts),
                        dtype=np.int64)
        layer_counts = np.zeros((num_layers, num_experts), dtype=np.int64)

        by_step_batch = {}
        for (token_step, layer_id, gpu_batch_id), selected in self.expert_selection_trace.items():
            by_step_batch.setdefault((token_step, gpu_batch_id), {})[layer_id] = selected
            flat = selected.reshape(-1, selected.shape[-1])
            for expert_id in flat.reshape(-1):
                layer_counts[layer_id, int(expert_id)] += 1

        for layers in by_step_batch.values():
            for layer_id in range(num_layers - 1):
                cur = layers.get(layer_id)
                nxt = layers.get(layer_id + 1)
                if cur is None or nxt is None:
                    continue
                cur_flat = cur.reshape(-1, cur.shape[-1])
                nxt_flat = nxt.reshape(-1, nxt.shape[-1])
                n = min(cur_flat.shape[0], nxt_flat.shape[0])
                for token_idx in range(n):
                    for src in cur_flat[token_idx]:
                        for dst in nxt_flat[token_idx]:
                            corr[layer_id, int(src), int(dst)] += 1

        return corr, layer_counts

    def save_expert_correlation(self, path, csv_path=None):
        corr, layer_counts = self.build_expert_correlation()
        payload = {
            "metadata": {
                "model": self.config.name,
                "num_moe_layers": self.config.num_hidden_layers,
                "num_experts": self.config.num_local_experts,
                "top_k": self.config.num_experts_per_tok,
                "history_l": 1,
                "prompt_len": self.task.prompt_len,
                "gen_len": self.task.gen_len,
                "num_gpu_batches": self.policy.num_gpu_batches,
                "gpu_batch_size": self.policy.gpu_batch_size,
            },
            "corr": {
                str(layer_id): {
                    str(src): {
                        str(dst): int(corr[layer_id, src, dst])
                        for dst in range(corr.shape[2])
                    }
                    for src in range(corr.shape[1])
                }
                for layer_id in range(corr.shape[0])
            },
            "layer_expert_counts": {
                str(layer_id): {
                    str(expert_id): int(layer_counts[layer_id, expert_id])
                    for expert_id in range(layer_counts.shape[1])
                }
                for layer_id in range(layer_counts.shape[0])
            },
        }

        with open(os.path.abspath(os.path.expanduser(path)), "w") as fout:
            json.dump(payload, fout, indent=2, sort_keys=True)

        if csv_path:
            with open(os.path.abspath(os.path.expanduser(csv_path)), "w", newline="") as fout:
                writer = csv.DictWriter(
                    fout, fieldnames=["layer", "source_expert", "target_expert", "count"])
                writer.writeheader()
                for layer_id in range(corr.shape[0]):
                    for src in range(corr.shape[1]):
                        for dst in range(corr.shape[2]):
                            writer.writerow({
                                "layer": layer_id,
                                "source_expert": src,
                                "target_expert": dst,
                                "count": int(corr[layer_id, src, dst]),
                            })

    def init_weight(self, j):
        expanded_path = os.path.abspath(os.path.expanduser(
            os.path.join(self.path, f"{self.config.name}-np")))
        check_path = os.path.join(expanded_path, "embed_tokens.weight")
        if not os.path.exists(check_path) and DUMMY_WEIGHT not in expanded_path:
            download_mixtral_weights(self.config.name, self.path)
        self.layers[j].init_weight(self.weight_home[j], expanded_path)

    def init_all_weights(self):
        self.weight_home = array_1d(self.num_layers, ValueHolder)
        for j in range(self.num_layers):
            self.init_weight(j)

    def init_cache(self, j, k):
        self.layers[j].init_cache_one_gpu_batch(self.cache_home[j][k])

    def load_weight(self, j, k):
        self.layers[j].current_token_step = self.current_token_step
        self.layers[j].load_weight(self.weight_home[j], self.weight_read_buf[j], k)

    def load_cache(self, i, j, k):
        self.layers[j].load_cache(self.cache_home[j][k], self.cache_read_buf[j][k], i)

    def store_cache(self, i, j, k):
        if i == self.task.gen_len - 1 and self.cache_write_buf[j][k].val is not None:
            self.cache_write_buf[j][k].pop()
            return
        self.layers[j].store_cache(self.cache_home[j][k], self.cache_write_buf[j][k], i)

    def delete_cache(self, j, k):
        v = self.cache_home[j][k].pop()
        if v:
            for x in v:
                x.delete()

    def update_attention_mask(self, i, k):
        if i > 0:
            mask = self.attention_mask[k]
            mask.val = mask.val.device.extend_attention_mask(mask.val, [True])
            return

        left = k * self.policy.gpu_batch_size
        right = left + self.policy.gpu_batch_size
        input_ids = self.output_ids[left:right, :self.task.prompt_len]
        val = self.env.gpu.allocate(
            (self.policy.gpu_batch_size, self.task.prompt_len), bool)
        val.load_from_np((input_ids != _pad_token_id(self.config)))
        self.attention_mask[k].store(val)

    def load_hidden(self, i, j, k):
        dst = self.layers[j].compute
        if j == 0:
            left = k * self.policy.gpu_batch_size
            right = left + self.policy.gpu_batch_size
            if i == 0:
                val = dst.allocate((self.policy.gpu_batch_size, self.task.prompt_len), np.int64)
                val.load_from_np(self.output_ids[left:right, :self.task.prompt_len])
            else:
                pos = self.task.prompt_len + i
                val = dst.allocate((self.policy.gpu_batch_size, 1), np.int64)
                val.load_from_np(self.output_ids[left:right, pos - 1:pos])
        else:
            val = self.hidden[i][j - 1][k].pop().move(dst)
        self.hidden[i][j][k].store(val)

    def store_hidden(self, i, j, k):
        if j == self.num_layers - 1:
            left = k * self.policy.gpu_batch_size
            right = left + self.policy.gpu_batch_size
            ids = self.hidden[i][j][k].pop().data.detach().cpu().numpy()
            pos = self.task.prompt_len + i
            if self.task.stop:
                stopped = self.stopped[left:right]
                self.output_ids[left:right, pos:pos+1] = np.where(
                    stopped, _pad_token_id(self.config), ids)
                stopped[:] = np.logical_or(stopped, ids == self.task.stop)
            else:
                self.output_ids[left:right, pos:pos+1] = ids
        else:
            x = self.hidden[i][j][k]
            if x.val:
                x.val = x.val.move(self.act_home)

    def compute_layer(self, i, j, k):
        self.layers[j].forward(
            self.hidden[i][j][k],
            self.cache_read_buf[j][k],
            self.weight_read_buf[j],
            self.attention_mask[k],
            self.cache_write_buf[j][k],
            i,
            k,
        )

    def sync(self):
        self.env.disk.synchronize()
        torch.cuda.synchronize()

    def sync_compute_stream(self):
        torch.cuda.current_stream().synchronize()

    def generate(self,
                 inputs: Union[np.array, List[List[int]]],
                 max_new_tokens: int = 32,
                 do_sample: bool = False,
                 temperature: float = 1.0,
                 stop: Optional[int] = None,
                 debug_mode: Optional[str] = None,
                 cut_gen_len: Optional[int] = None,
                 verbose: int = 0):
        if debug_mode not in (None, "normal"):
            raise ValueError("MixtralLM currently implements only no-overlap normal mode")

        task = Task(
            inputs=inputs,
            prompt_len=len(inputs[0]),
            gen_len=max_new_tokens,
            cut_gen_len=cut_gen_len,
            do_sample=do_sample,
            temperature=temperature,
            stop=stop,
        )
        self.execute_gen_len = task.cut_gen_len if task.cut_gen_len else task.gen_len

        self.output_ids = np.full((len(task.inputs), task.prompt_len + task.gen_len),
            _pad_token_id(self.config), dtype=np.int64)
        self.output_ids[:, :task.prompt_len] = np.asarray(task.inputs)
        self.stopped = np.zeros((len(task.inputs), 1), dtype=bool)
        assert self.policy.gpu_batch_size * self.policy.num_gpu_batches == len(task.inputs)

        for j in range(self.num_layers):
            for k in range(self.num_gpu_batches):
                self.cache_home[j][k].clear()
                self.cache_read_buf[j][k].clear()
                self.cache_write_buf[j][k].clear()
        for j in range(self.num_layers):
            self.weight_read_buf[j].clear()
        for k in range(self.num_gpu_batches):
            self.attention_mask[k].clear()

        self.hidden = array_3d(task.gen_len, self.num_layers, self.num_gpu_batches, ValueHolder)
        self.set_task(task)
        self.expert_selection_trace = {}
        self.hot_prefetch_stats = self._new_hot_prefetch_stats()
        self.hot_prefetch_layer_stats = self._new_hot_prefetch_layer_stats()
        self.async_hot_expert_buf = {}
        self.async_moe_header_buf = {}
        self.async_attention_buf = {}
        self.async_hot_expert_leak_count = 0
        self.zigzag_attention_prefetch_skipped = 0
        for j in range(self.num_layers):
            for k in range(self.num_gpu_batches):
                self.init_cache(j, k)

        if self.zigzag_block_schedule:
            self.generation_loop_zigzag_block_schedule()
        else:
            self.generation_loop_normal()

        for j in range(self.num_layers):
            for k in range(self.num_gpu_batches):
                self.delete_cache(j, k)

        if self.collect_expert_correlation and self.expert_correlation_output:
            self.save_expert_correlation(
                self.expert_correlation_output, self.expert_correlation_csv)

        return self.output_ids

    def generation_loop_normal(self):
        for i in range(self.execute_gen_len):
            self.current_token_step = i
            phase = "prefill" if i == 0 else "decode"
            timers(f"{phase}_total").start()
            timers("generate").start()
            for k in range(self.num_gpu_batches):
                self.update_attention_mask(i, k)
            for j in range(self.num_layers):
                self.current_token_step = i
                is_moe = isinstance(self.layers[j], MixtralMoE)
                is_attention = isinstance(self.layers[j], MixtralAttention)
                next_attention_prefetch = (
                    is_moe and self.hot_expert_prefetch and
                    j + 1 < self.num_layers and
                    isinstance(self.layers[j + 1], MixtralAttention))
                if is_moe:
                    timers(f"moe_{phase}_layer_e2e").start()
                for k in range(self.num_gpu_batches):
                    self.load_weight(j, k)
                if is_moe and self.hot_expert_prefetch:
                    self.sync_compute_stream()
                else:
                    self.sync()
                attention_prefetch = (
                    is_attention and self.hot_expert_prefetch and
                    j + 1 < self.num_layers and
                    isinstance(self.layers[j + 1], MixtralMoE))
                if attention_prefetch:
                    self.launch_attention_moe_prefetch(
                        i, self.layers[j + 1].layer_id,
                        range(self.num_gpu_batches))
                sync_func = self.sync_compute_stream if attention_prefetch else self.sync
                if is_moe and self.policy.overlap and self.num_gpu_batches > 1:
                    for k in range(self.num_gpu_batches):
                        self.load_hidden(i, j, k)
                    if next_attention_prefetch:
                        self.launch_async_attention(
                            i, self.layers[j + 1].layer_id)
                    self.layers[j].forward_multi(
                        [self.hidden[i][j][k] for k in range(self.num_gpu_batches)],
                        self.weight_read_buf[j],
                        i,
                    )
                    for k in range(self.num_gpu_batches):
                        self.store_hidden(i, j, k)
                    self.sync()
                else:
                    for k in range(self.num_gpu_batches):
                        self.load_cache(i, j, k)
                        sync_func()
                        self.load_hidden(i, j, k)
                        if next_attention_prefetch and k == 0:
                            self.launch_async_attention(
                                i, self.layers[j + 1].layer_id)
                        self.compute_layer(i, j, k)
                        self.store_hidden(i, j, k)
                        self.store_cache(i, j, k)
                        sync_func()
                if is_moe:
                    timers(f"moe_{phase}_layer_e2e").stop()
            timers("generate").stop()
            timers(f"{phase}_total").stop()
        self._clear_unconsumed_async_hot_experts()

    def _clear_unconsumed_async_hot_experts(self):
        leaked = 0
        for copied in self.async_hot_expert_buf.values():
            for tensors in copied.values():
                for tensor, donate in tensors:
                    if donate:
                        tensor.delete()
                leaked += 1
        if leaked:
            self.async_hot_expert_leak_count += leaked
            self.async_hot_expert_buf = {}
            torch.cuda.empty_cache()

    def _zigzag_batch_order(self, block_id):
        order = list(range(self.num_gpu_batches))
        if block_id % 2 == 1:
            order.reverse()
        return order

    def _can_launch_zigzag_attention_prefetch(self):
        if not torch.cuda.is_available():
            return False
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < self.zigzag_attention_prefetch_min_free_bytes:
            self.zigzag_attention_prefetch_skipped += 1
            return False
        return True

    def _run_non_moe_layer_block(self, i, j, batch_order):
        self.layers[j].weight_pop_batch_id = batch_order[-1]
        for k in range(self.num_gpu_batches):
            self.load_weight(j, k)
        self.sync()
        for k in batch_order:
            self.load_cache(i, j, k)
            self.sync()
            self.load_hidden(i, j, k)
            self.compute_layer(i, j, k)
            self.store_hidden(i, j, k)
            self.store_cache(i, j, k)
            self.sync()
        if hasattr(self.layers[j], "weight_pop_batch_id"):
            delattr(self.layers[j], "weight_pop_batch_id")

    def _run_attention_block_for_zigzag(self, i, j, batch_order):
        self.layers[j].weight_pop_batch_id = batch_order[-1]
        for k in range(self.num_gpu_batches):
            self.load_weight(j, k)
        self.sync()
        next_is_moe = (
            self.hot_expert_prefetch and j + 1 < self.num_layers and
            isinstance(self.layers[j + 1], MixtralMoE))
        if next_is_moe:
            self.launch_attention_moe_prefetch(
                i, self.layers[j + 1].layer_id, batch_order)
        sync_func = self.sync_compute_stream if next_is_moe else self.sync
        for k in batch_order:
            self.load_cache(i, j, k)
            sync_func()
            self.load_hidden(i, j, k)
            self.compute_layer(i, j, k)
            self.store_hidden(i, j, k)
            self.store_cache(i, j, k)
            sync_func()
        if hasattr(self.layers[j], "weight_pop_batch_id"):
            delattr(self.layers[j], "weight_pop_batch_id")

    def _run_moe_block_for_zigzag(self, i, j, batch_order):
        phase = "prefill" if i == 0 else "decode"
        timers(f"moe_{phase}_layer_e2e").start()
        self.layers[j].weight_pop_batch_id = batch_order[-1]
        for k in range(self.num_gpu_batches):
            self.load_weight(j, k)
        if self.hot_expert_prefetch:
            self.sync_compute_stream()
        else:
            self.sync()

        next_attention_prefetch = (
            self.hot_expert_prefetch and j + 1 < self.num_layers and
            isinstance(self.layers[j + 1], MixtralAttention) and
            self._can_launch_zigzag_attention_prefetch())

        if self.policy.overlap and self.num_gpu_batches > 1:
            for k in batch_order:
                self.load_hidden(i, j, k)
            if next_attention_prefetch:
                self.launch_async_attention(i, self.layers[j + 1].layer_id)
            gate_ctx = self.layers[j].begin_multi_gate_block(
                [self.hidden[i][j][k] for k in batch_order],
                self.weight_read_buf[j],
                i,
                batch_order,
            )
            self.layers[j].finish_multi_expert_block(gate_ctx)
            for k in batch_order:
                self.store_hidden(i, j, k)
            self.sync()
        else:
            for idx, k in enumerate(batch_order):
                self.load_hidden(i, j, k)
                self.compute_layer(i, j, k)
                self.store_hidden(i, j, k)
                self.sync()
        if hasattr(self.layers[j], "weight_pop_batch_id"):
            delattr(self.layers[j], "weight_pop_batch_id")
        timers(f"moe_{phase}_layer_e2e").stop()

    def generation_loop_zigzag_block_schedule(self):
        for i in range(self.execute_gen_len):
            self.current_token_step = i
            phase = "prefill" if i == 0 else "decode"
            timers(f"{phase}_total").start()
            timers("generate").start()
            timers(f"{phase}_zigzag_block_schedule").start()
            for k in range(self.num_gpu_batches):
                self.update_attention_mask(i, k)

            # Input embedding is a standalone block before transformer blocks.
            self.current_token_step = i
            self._run_non_moe_layer_block(
                i, 0, self._zigzag_batch_order(0))

            block_id = 0
            j = 1
            while j < self.num_layers - 1:
                self.current_token_step = i
                batch_order = self._zigzag_batch_order(block_id)
                if isinstance(self.layers[j], MixtralAttention):
                    self._run_attention_block_for_zigzag(i, j, batch_order)
                    j += 1
                    if j < self.num_layers - 1 and isinstance(self.layers[j], MixtralMoE):
                        self._run_moe_block_for_zigzag(i, j, batch_order)
                        j += 1
                    block_id += 1
                elif isinstance(self.layers[j], MixtralMoE):
                    self._run_moe_block_for_zigzag(i, j, batch_order)
                    j += 1
                    block_id += 1
                else:
                    self._run_non_moe_layer_block(i, j, batch_order)
                    j += 1

            # Output projection is a standalone block after transformer blocks.
            self.current_token_step = i
            self._run_non_moe_layer_block(
                i, self.num_layers - 1,
                self._zigzag_batch_order(block_id))
            timers(f"{phase}_zigzag_block_schedule").stop()
            timers("generate").stop()
            timers(f"{phase}_total").stop()
        self._clear_unconsumed_async_hot_experts()


def _read_prompt_file(path):
    with open(os.path.abspath(os.path.expanduser(path))) as fin:
        return [line.rstrip("\n").replace("\\n", "\n") for line in fin if line.strip()]


def get_test_inputs(prompt_len, num_prompts, tokenizer, prompt=None, prompt_file=None):
    if tokenizer is None:
        inputs = np.full((num_prompts, prompt_len), 1, dtype=np.int64)
        inputs[:, 0] = 2
        return inputs

    if prompt_file:
        prompts = _read_prompt_file(prompt_file)
        if len(prompts) < num_prompts:
            raise ValueError(
                f"prompt file has {len(prompts)} prompts, need {num_prompts}")
        prompts = prompts[:num_prompts]
    else:
        prompt = prompt or "Paris is the capital city of"
        prompts = [prompt] * num_prompts
    inputs = tokenizer(prompts, padding="max_length", max_length=prompt_len,
                       truncation=True,
                       return_tensors="np")
    return inputs.input_ids


def run_mixtral(args):
    multi_batch_shared_experts = args.multi_batch_shared_experts
    if _is_dummy_path(args.path):
        config = _dummy_mixtral_config(args.model, args.prompt_len, args.gen_len)
    else:
        config = get_mixtral_config(args.model)
    gpu = TorchDevice("cuda:0")
    cpu = TorchDevice("cpu")
    disk = TorchDisk(args.offload_dir)
    env = ExecutionEnv(gpu=gpu, cpu=cpu, disk=disk,
                       mixed=TorchMixedDevice([gpu, cpu, disk]))

    policy = Policy(
        args.gpu_batch_size,
        args.num_gpu_batches,
        args.percent[0], args.percent[1],
        args.percent[2], args.percent[3],
        args.percent[4], args.percent[5],
        overlap=multi_batch_shared_experts,
        sep_layer=True,
        pin_weight=args.pin_weight,
        cpu_cache_compute=False,
        attn_sparsity=1.0,
        compress_weight=args.compress_weight,
        comp_weight_config=klotski_weight_config(group_dim=0),
        compress_cache=args.compress_cache,
        comp_cache_config=klotski_cache_config(group_dim=2),
    )

    tokenizer = None
    if not _is_dummy_path(args.path):
        tokenizer = AutoTokenizer.from_pretrained(
            _hf_mixtral_name(args.model), padding_side="left")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        config = get_mixtral_config(
            args.model,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    inputs = get_test_inputs(
        args.prompt_len, args.gpu_batch_size * args.num_gpu_batches, tokenizer,
        args.prompt, args.prompt_file)
    model = MixtralLM(config, env, args.path, policy)
    model._init_expert_correlation_trace(
        args.collect_expert_correlation,
        args.expert_correlation_output,
        args.expert_correlation_csv,
    )
    model._init_hot_expert_prefetch(
        args.hot_expert_prefetch,
        args.expert_correlation_input,
        args.hot_expert_k,
    )
    model.adjust_expert_order = args.adjust_expert_order
    model.missing_expert_prefetch_window = args.missing_expert_prefetch_window
    model.missing_expert_prefetch_streams = [
        torch.cuda.Stream()
        for _ in range(model.missing_expert_prefetch_window)
    ]
    model.zigzag_block_schedule = args.zigzag_block_schedule
    output_ids = model.generate(
        inputs,
        max_new_tokens=args.gen_len,
        do_sample=args.do_sample,
        temperature=args.temperature,
        stop=(tokenizer.eos_token_id if tokenizer is not None else _eos_token_id(config)),
        cut_gen_len=args.cut_gen_len,
    )
    if tokenizer is None:
        print(output_ids[0])
    else:
        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        print(outputs[0])
    if args.print_benchmark_json:
        print("BENCHMARK_JSON " + json.dumps(
            build_benchmark_stats(
                args, config, multi_batch_shared_experts,
                model.hot_prefetch_stats, model.hot_prefetch_layer_stats,
                model.async_hot_expert_leak_count,
                model.zigzag_attention_prefetch_skipped),
            sort_keys=True))
    env.close_copy_threads()


def _timer_sum(name):
    return timers(name).elapsed("sum") if name in timers else 0.0


def _timer_count(name):
    return len(timers(name).costs) if name in timers else 0


def build_benchmark_stats(
        args, config, multi_batch_shared_experts=None, hot_prefetch_stats=None,
        hot_prefetch_layer_stats=None, async_hot_expert_leak_count=0,
        zigzag_attention_prefetch_skipped=0):
    if multi_batch_shared_experts is None:
        multi_batch_shared_experts = args.multi_batch_shared_experts
    batch = args.gpu_batch_size * args.num_gpu_batches
    gen_len = args.cut_gen_len if args.cut_gen_len is not None else args.gen_len
    num_moe_layers = config.num_hidden_layers
    prefill_model_tokens = batch * args.prompt_len
    decode_model_tokens = batch * max(gen_len - 1, 0)

    prefill_total = _timer_sum("prefill_total")
    decode_total = _timer_sum("decode_total")
    generate_total = _timer_sum("generate")

    stats = {
        "model": args.model,
        "path": args.path,
        "method": (
            "zigzag_block_schedule"
            if args.zigzag_block_schedule
            else
            "klotski_adjust_order"
            if args.adjust_expert_order
            else "hot_expert_prefetch"
            if args.hot_expert_prefetch
            else "multi_batch_shared_routed_experts"
            if multi_batch_shared_experts and args.num_gpu_batches > 1
            else "no_overlap_routed_experts"),
        "gpu_batch_size": args.gpu_batch_size,
        "num_gpu_batches": args.num_gpu_batches,
        "batch_size": batch,
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "cut_gen_len": args.cut_gen_len,
        "measured_gen_len": gen_len,
        "num_moe_layers": num_moe_layers,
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
        "multi_batch_shared_experts": multi_batch_shared_experts,
        "zigzag_block_schedule": args.zigzag_block_schedule,
        "hot_expert_prefetch": args.hot_expert_prefetch,
        "adjust_expert_order": args.adjust_expert_order,
        "transfer_completion_order": args.adjust_expert_order,
        "async_hot_expert_leak_count": async_hot_expert_leak_count,
        "zigzag_attention_prefetch_skipped": zigzag_attention_prefetch_skipped,
        "cuda_stream_count": 3 + max(1, args.missing_expert_prefetch_window),
        "expert_prefetch_cuda_stream": args.hot_expert_prefetch,
        "non_expert_prefetch_cuda_stream": args.hot_expert_prefetch,
        "missing_expert_prefetch_window": args.missing_expert_prefetch_window,
        "hot_expert_k": args.hot_expert_k or config.num_experts_per_tok,
        "expert_correlation_input": args.expert_correlation_input,
        "prefill_model_tokens": prefill_model_tokens,
        "decode_model_tokens": decode_model_tokens,
        "prefill_total_s": prefill_total,
        "decode_total_s": decode_total,
        "prefill_tok_s": (
            prefill_model_tokens / prefill_total if prefill_total > 0 else 0.0),
        "decode_tok_s": (
            decode_model_tokens / decode_total if decode_total > 0 else 0.0),
        "generate_total_s": generate_total,
        "generate_model_tok_s": (
            batch * gen_len / generate_total if generate_total > 0 else 0.0),
        "moe_prefill_layer_e2e_s": _timer_sum("moe_prefill_layer_e2e"),
        "moe_decode_layer_e2e_s": _timer_sum("moe_decode_layer_e2e"),
        "moe_prefill_layer_calls": _timer_count("moe_prefill_layer_e2e"),
        "moe_decode_layer_calls": _timer_count("moe_decode_layer_e2e"),
    }

    for phase in ("prefill", "decode"):
        for part in ("gate", "expert_load", "expert_compute"):
            name = f"moe_{phase}_{part}"
            stats[f"{name}_s"] = _timer_sum(name)
            stats[f"{name}_calls"] = _timer_count(name)
        name = f"moe_{phase}_hot_expert_prefetch"
        stats[f"{name}_s"] = _timer_sum(name)
        stats[f"{name}_calls"] = _timer_count(name)
        wait_name = f"moe_{phase}_hot_expert_prefetch_wait"
        stats[f"{wait_name}_s"] = _timer_sum(wait_name)
        stats[f"{wait_name}_calls"] = _timer_count(wait_name)
        gate_prefetch = f"moe_{phase}_gate_prefetch"
        stats[f"{gate_prefetch}_s"] = _timer_sum(gate_prefetch)
        stats[f"{gate_prefetch}_calls"] = _timer_count(gate_prefetch)
        gate_wait = f"moe_{phase}_gate_prefetch_wait"
        stats[f"{gate_wait}_s"] = _timer_sum(gate_wait)
        stats[f"{gate_wait}_calls"] = _timer_count(gate_wait)
        attention_prefetch = f"attention_{phase}_weight_prefetch"
        stats[f"{attention_prefetch}_s"] = _timer_sum(attention_prefetch)
        stats[f"{attention_prefetch}_calls"] = _timer_count(attention_prefetch)
        attention_wait = f"attention_{phase}_weight_prefetch_wait"
        stats[f"{attention_wait}_s"] = _timer_sum(attention_wait)
        stats[f"{attention_wait}_calls"] = _timer_count(attention_wait)
        zigzag_timer = f"{phase}_zigzag_block_schedule"
        stats[f"{zigzag_timer}_s"] = _timer_sum(zigzag_timer)
        stats[f"{zigzag_timer}_calls"] = _timer_count(zigzag_timer)
        missing_wait = f"moe_{phase}_missing_expert_wait"
        stats[f"{missing_wait}_s"] = _timer_sum(missing_wait)
        stats[f"{missing_wait}_calls"] = _timer_count(missing_wait)
        phase_stats = (hot_prefetch_stats or {}).get(phase, {})
        predicted = phase_stats.get("predicted_experts", 0)
        used = phase_stats.get("used_experts", 0)
        hits = phase_stats.get("hit_experts", 0)
        calls = phase_stats.get("calls", 0)
        exact = phase_stats.get("exact_matches", 0)
        stats[f"moe_{phase}_hot_prefetch_eval_calls"] = calls
        stats[f"moe_{phase}_hot_prefetch_predicted_experts"] = predicted
        stats[f"moe_{phase}_hot_prefetch_used_experts"] = used
        stats[f"moe_{phase}_hot_prefetch_hit_experts"] = hits
        stats[f"moe_{phase}_hot_prefetch_exact_matches"] = exact
        stats[f"moe_{phase}_hot_prefetch_precision"] = (
            hits / predicted if predicted > 0 else 0.0)
        stats[f"moe_{phase}_hot_prefetch_recall"] = (
            hits / used if used > 0 else 0.0)
        stats[f"moe_{phase}_hot_prefetch_exact_match_rate"] = (
            exact / calls if calls > 0 else 0.0)

    if hot_prefetch_layer_stats:
        stats["hot_prefetch_layer_expert_stats"] = {}
        for phase, phase_stats in hot_prefetch_layer_stats.items():
            stats["hot_prefetch_layer_expert_stats"][phase] = {}
            for layer_id, layer_stats in phase_stats.items():
                layer_payload = {}
                for expert_id, expert_stats in layer_stats.items():
                    predicted = expert_stats["predicted"]
                    used = expert_stats["used"]
                    hit = expert_stats["hit"]
                    if predicted == 0 and used == 0:
                        continue
                    layer_payload[str(expert_id)] = {
                        "predicted": predicted,
                        "used": used,
                        "hit": hit,
                        "precision": hit / predicted if predicted > 0 else 0.0,
                        "recall": hit / used if used > 0 else 0.0,
                    }
                if layer_payload:
                    stats["hot_prefetch_layer_expert_stats"][phase][
                        str(layer_id)] = layer_payload
    return stats


def add_parser_arguments(parser):
    parser.add_argument("--model", type=str, default="mistralai/Mixtral-8x7B-v0.1")
    parser.add_argument("--path", type=str, default=DEFAULT_MIXTRAL_WEIGHT_PATH)
    parser.add_argument("--offload-dir", type=str, default=DEFAULT_MIXTRAL_OFFLOAD_DIR)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--gen-len", type=int, default=32)
    parser.add_argument("--prompt", type=str, default="Paris is the capital city of")
    parser.add_argument("--prompt-file", type=str)
    parser.add_argument("--cut-gen-len", type=int)
    parser.add_argument("--gpu-batch-size", type=int, default=1)
    parser.add_argument("--num-gpu-batches", type=int, default=1)
    parser.add_argument("--percent", nargs="+", type=int,
        default=SAFE_MIXTRAL_PERCENT)
    parser.add_argument("--pin-weight", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--multi-batch-shared-experts", type=str2bool,
        nargs="?", const=True, default=False)
    parser.add_argument("--compress-weight", action="store_true")
    parser.add_argument("--compress-cache", action="store_true")
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--print-benchmark-json", action="store_true")
    parser.add_argument("--collect-expert-correlation", action="store_true")
    parser.add_argument("--expert-correlation-output", type=str)
    parser.add_argument("--expert-correlation-csv", type=str)
    parser.add_argument("--hot-expert-prefetch", action="store_true")
    parser.add_argument("--expert-correlation-input", type=str)
    parser.add_argument("--hot-expert-k", type=int)
    parser.add_argument("--adjust-expert-order", action="store_true")
    parser.add_argument("--missing-expert-prefetch-window", type=int, default=4)
    parser.add_argument("--zigzag-block-schedule", action="store_true")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_parser_arguments(parser)
    args = parser.parse_args()
    assert len(args.percent) == 6
    run_mixtral(args)
