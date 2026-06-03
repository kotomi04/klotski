import argparse
import dataclasses
import glob
import os
import shutil

import numpy as np
from tqdm import tqdm


import dataclasses
import numpy as np


@dataclasses.dataclass(frozen=True)
class MixtralConfig:
    name: str = "mixtral-8x7b"

    # Transformer structure
    num_hidden_layers: int = 32
    max_seq_len: int = 32768
    hidden_size: int = 4096
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    intermediate_size: int = 14336

    # MoE structure
    num_local_experts: int = 8
    num_experts_per_tok: int = 2

    # Token / norm
    vocab_size: int = 32000
    pad_token_id: int = 0
    eos_token_id: int = 2
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    rope_theta: float = 1000000.0

    # dtype
    dtype: type = np.float16

    @property
    def dtype_bytes(self):
        if self.dtype == np.float16:
            return 2
        if self.dtype == np.float32:
            return 4
        if self.dtype == np.dtype("bfloat16"):
            return 2
        return 2

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    def attention_bytes_per_layer(self):
        """
        Mixtral uses GQA:
        q_proj: hidden_size -> num_attention_heads * head_dim
        k_proj: hidden_size -> num_key_value_heads * head_dim
        v_proj: hidden_size -> num_key_value_heads * head_dim
        o_proj: hidden_size -> hidden_size

        Bias is usually False in Mixtral.
        """
        h = self.hidden_size
        q = h * h
        k = h * self.num_key_value_heads * self.head_dim
        v = h * self.num_key_value_heads * self.head_dim
        o = h * h
        return (q + k + v + o) * self.dtype_bytes

    def expert_bytes_per_expert(self):
        """
        Each Mixtral expert is SwiGLU-style FFN:
        w1: hidden_size -> intermediate_size
        w3: hidden_size -> intermediate_size
        w2: intermediate_size -> hidden_size

        total = 3 * hidden_size * intermediate_size
        """
        h = self.hidden_size
        f = self.intermediate_size
        return (3 * h * f) * self.dtype_bytes

    def moe_bytes_per_layer(self):
        """
        One MoE layer contains:
        - router/gate: hidden_size -> num_local_experts
        - experts: num_local_experts * expert FFN
        """
        h = self.hidden_size
        gate = h * self.num_local_experts * self.dtype_bytes
        experts = self.num_local_experts * self.expert_bytes_per_expert()
        return gate + experts

    def norm_bytes_per_layer(self):
        """
        Mixtral has RMSNorm weights, usually:
        input_layernorm + post_attention_layernorm
        """
        h = self.hidden_size
        return 2 * h * self.dtype_bytes

    def embedding_bytes(self):
        return self.vocab_size * self.hidden_size * self.dtype_bytes

    def lm_head_bytes(self):
        """
        Mixtral tie_word_embeddings is usually false,
        so lm_head is another vocab_size x hidden_size matrix.
        """
        return self.vocab_size * self.hidden_size * self.dtype_bytes

    def model_bytes(self):
        return (
            self.num_hidden_layers *
            (
                self.attention_bytes_per_layer()
                + self.moe_bytes_per_layer()
                + self.norm_bytes_per_layer()
            )
            + self.embedding_bytes()
            + self.lm_head_bytes()
        )

    def activated_model_bytes_per_token(self):
        """
        The effective parameters used per token:
        attention + selected experts + norms + rough embedding/lm_head.
        This is not total model size, but useful for compute estimation.
        """
        h = self.hidden_size
        gate = h * self.num_local_experts * self.dtype_bytes
        selected_experts = self.num_experts_per_tok * self.expert_bytes_per_expert()
        return (
            self.num_hidden_layers *
            (
                self.attention_bytes_per_layer()
                + gate
                + selected_experts
                + self.norm_bytes_per_layer()
            )
            + self.embedding_bytes()
            + self.lm_head_bytes()
        )

    def cache_bytes(self, batch_size, seq_len):
        """
        KV cache for GQA:
        K and V only have num_key_value_heads, not num_attention_heads.
        shape roughly:
        [layers, batch, seq_len, 2, num_key_value_heads, head_dim]
        """
        return (
            self.num_hidden_layers
            * batch_size
            * seq_len
            * 2
            * self.num_key_value_heads
            * self.head_dim
            * self.dtype_bytes
        )

    def hidden_bytes(self, batch_size, seq_len):
        return batch_size * seq_len * self.hidden_size * self.dtype_bytes


def get_mixtral_config(name, **kwargs):
    name = name.lower()

    if "/" in name:
        name = name.split("/")[-1].lower()

    if name in [
        "mixtral-8x7b",
        "mixtral-8x7b-v0.1",
        "mixtral-8x7b-instruct-v0.1",
    ]:
        config = MixtralConfig(
            name=name,
            num_hidden_layers=32,
            max_seq_len=32768,
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=8,
            intermediate_size=14336,
            num_local_experts=8,
            num_experts_per_tok=2,
            vocab_size=32000,
            rope_theta=1000000.0,
            dtype=np.float16,
        )

    elif name in [
        "mixtral-8x22b",
        "mixtral-8x22b-v0.1",
        "mixtral-8x22b-instruct-v0.1",
    ]:
        config = MixtralConfig(
            name=name,
            num_hidden_layers=56,
            max_seq_len=65536,
            hidden_size=6144,
            num_attention_heads=48,
            num_key_value_heads=8,
            intermediate_size=16384,
            num_local_experts=8,
            num_experts_per_tok=2,
            vocab_size=32000,
            rope_theta=1000000.0,
            dtype=np.float16,
        )

    else:
        raise ValueError(f"Invalid Mixtral model name: {name}")

    return dataclasses.replace(config, **kwargs)


global torch_linear_init_backup
global torch_layer_norm_init_backup

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DEFAULT_MIXTRAL_WEIGHT_PATH = os.path.join(REPO_ROOT, "mixtral_weights")


def disable_torch_init():
    """
    Disable the redundant torch default initialization to accelerate model creation.
    """
    import torch
    global torch_linear_init_backup
    global torch_layer_norm_init_backup

    torch_linear_init_backup = torch.nn.Linear.reset_parameters
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)

    torch_layer_norm_init_backup = torch.nn.LayerNorm.reset_parameters
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)


def restore_torch_init():
    """Rollback the change made by disable_torch_init."""
    import torch
    setattr(torch.nn.Linear, "reset_parameters", torch_linear_init_backup)
    setattr(torch.nn.LayerNorm, "reset_parameters", torch_layer_norm_init_backup)


def disable_hf_opt_init():
    """
    Disable the redundant default initialization to accelerate model creation.
    """
    import transformers

    setattr(transformers.models.opt.modeling_opt.OPTPreTrainedModel,
            "_init_weights", lambda *args, **kwargs: None)


def download_opt_weights(model_name, path):
    from huggingface_hub import snapshot_download
    import torch

    print(f"Load the pre-trained pytorch weights of {model_name} from huggingface. "
          f"The downloading and cpu loading can take dozens of minutes. "
          f"If it seems to get stuck, you can monitor the progress by "
          f"checking the memory usage of this process.")

    if "opt" in model_name:
        hf_model_name = "facebook/" + model_name
    elif "galactica" in model_name:
        hf_model_name = "facebook/" + model_name

    folder = snapshot_download(hf_model_name, allow_patterns="*.bin")
    bin_files = glob.glob(os.path.join(folder, "*.bin"))

    if "/" in model_name:
        model_name = model_name.split("/")[1].lower()
    path = os.path.join(path, f"{model_name}-np")
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(path, exist_ok=True)

    for bin_file in tqdm(bin_files, desc="Convert format"):
        state = torch.load(bin_file)
        for name, param in tqdm(state.items(), leave=False):
            name = name.replace("model.", "")
            name = name.replace("decoder.final_layer_norm", "decoder.layer_norm")
            param_path = os.path.join(path, name)
            with open(param_path, "wb") as f:
                np.save(f, param.cpu().detach().numpy())

            # shared embedding
            if "decoder.embed_tokens.weight" in name:
                shutil.copy(param_path, param_path.replace(
                    "decoder.embed_tokens.weight", "lm_head.weight"))

def download_mixtral_weights(model_name, path):
    import os
    import glob
    import shutil
    import numpy as np
    from tqdm import tqdm
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    import torch

    print(
        f"Load Mixtral weights of {model_name} from HuggingFace. "
        f"This may take a long time and need large disk space."
    )

    # 例如：
    # model_name = "mistralai/Mixtral-8x7B-v0.1"
    # model_name = "mistralai/Mixtral-8x22B-v0.1"
    if "/" in model_name:
        hf_model_name = model_name
    else:
        model_name_l = model_name.lower()
        if "8x7b" in model_name_l:
            hf_model_name = "mistralai/Mixtral-8x7B-Instruct-v0.1" if "instruct" in model_name_l else "mistralai/Mixtral-8x7B-v0.1"
        elif "8x22b" in model_name_l:
            hf_model_name = "mistralai/Mixtral-8x22B-Instruct-v0.1" if "instruct" in model_name_l else "mistralai/Mixtral-8x22B-v0.1"
        else:
            raise ValueError(f"Invalid Mixtral model name: {model_name}")

    folder = snapshot_download(
        hf_model_name,
        allow_patterns=[
            "*.safetensors",
            "config.json",
            "tokenizer*",
            "*.json",
        ],
    )

    safetensor_files = sorted(glob.glob(os.path.join(folder, "*.safetensors")))

    if len(safetensor_files) == 0:
        raise FileNotFoundError(
            f"No safetensors files found for {hf_model_name}. "
            f"Check whether the model uses .bin instead."
        )

    # 输出目录名
    short_name = model_name.split("/")[-1].lower()
    out_path = os.path.join(path, f"{short_name}-np")
    out_path = os.path.abspath(os.path.expanduser(out_path))
    os.makedirs(out_path, exist_ok=True)

    for st_file in tqdm(safetensor_files, desc="Convert safetensors to numpy"):
        state = load_file(st_file, device="cpu")

        for name, param in tqdm(state.items(), leave=False):
            # Mixtral 的参数名通常类似：
            # model.embed_tokens.weight
            # model.layers.0.self_attn.q_proj.weight
            # model.layers.0.block_sparse_moe.gate.weight
            # model.layers.0.block_sparse_moe.experts.0.w1.weight
            # model.norm.weight
            # lm_head.weight

            name = name.replace("model.", "")

            param_path = os.path.join(out_path, name)

            # 确保子目录存在
            os.makedirs(os.path.dirname(param_path), exist_ok=True)

            arr = param.cpu().detach()

            if arr.dtype == torch.bfloat16:
                arr = arr.to(torch.float16)

            with open(param_path, "wb") as f:
                np.save(f, arr.numpy())

    print(f"Finished converting Mixtral weights to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str)
    parser.add_argument("--path", type=str, default=DEFAULT_MIXTRAL_WEIGHT_PATH)
    args = parser.parse_args()

    download_mixtral_weights(args.model, args.path)
