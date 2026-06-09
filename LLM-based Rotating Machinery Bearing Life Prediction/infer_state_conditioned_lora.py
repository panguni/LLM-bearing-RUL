#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
State-conditioned LoRA inference for sequence-to-one RUL prediction.

This public framework template matches `finetune_state_conditioned_lora.py`.
It loads a PEFT adapter plus the saved dynamics/gate checkpoint and evaluates
RUL predictions over Bearing* JSONL folders.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
from dataclasses import dataclass
from glob import glob
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


FEATURE_NAMES = [
    "ht_amp_rms",
    "fd_rms_050_150",
    "fd_rms_BPFO",
    "fd_rms_BALL_BPFI",
    "fd_rms_HF1",
    "fd_rms_HF2",
]


@dataclass
class InferConfig:
    base_model: str
    test_root: str
    checkpoint_root: str
    output_dir: str
    group_key: str = "All"
    epochs: Tuple[str, ...] = ("last",)
    max_len: int = 2500
    seq_max_steps: int = 10
    feature_dim_per_channel: int = 6
    dynamics_state_dim: int = 64
    dynamics_hidden_dim: int = 128
    lora_targets: Tuple[str, ...] = ("q_proj", "k_proj")
    load_in_4bit: bool = True
    obs_samples: int = 10
    temperature: float = 0.4
    top_p: float = 0.8
    max_new_tokens: int = 6
    smoothing_window: int = 15
    seed: int = 42
    no_cache: bool = False

    @property
    def dynamics_input_dim(self) -> int:
        return self.feature_dim_per_channel * 2


def parse_args() -> InferConfig:
    parser = argparse.ArgumentParser(description="Run state-conditioned LoRA RUL inference.")
    parser.add_argument("--base-model", required=True, help="Base causal LM path or model identifier.")
    parser.add_argument("--test-root", required=True, help="Root directory containing Bearing* test folders.")
    parser.add_argument("--checkpoint-root", required=True, help="Training output root containing group_* checkpoints.")
    parser.add_argument("--output-dir", required=True, help="Directory for inference results.")
    parser.add_argument("--group-key", default="All")
    parser.add_argument("--epochs", default="last", help="Comma-separated checkpoint tags, for example epoch10,last.")
    parser.add_argument("--max-len", type=int, default=2500)
    parser.add_argument("--seq-max-steps", type=int, default=10)
    parser.add_argument("--dynamics-state-dim", type=int, default=64)
    parser.add_argument("--dynamics-hidden-dim", type=int, default=128)
    parser.add_argument("--lora-targets", default="q_proj,k_proj")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--obs-samples", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--smoothing-window", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    return InferConfig(
        base_model=args.base_model,
        test_root=args.test_root,
        checkpoint_root=args.checkpoint_root,
        output_dir=args.output_dir,
        group_key=args.group_key,
        epochs=tuple(x.strip() for x in args.epochs.split(",") if x.strip()),
        max_len=args.max_len,
        seq_max_steps=args.seq_max_steps,
        dynamics_state_dim=args.dynamics_state_dim,
        dynamics_hidden_dim=args.dynamics_hidden_dim,
        lora_targets=tuple(x.strip() for x in args.lora_targets.split(",") if x.strip()),
        load_in_4bit=not args.no_4bit,
        obs_samples=args.obs_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        smoothing_window=args.smoothing_window,
        seed=args.seed,
        no_cache=args.no_cache,
    )


def preferred_compute_dtype() -> torch.dtype:
    if torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tag_float(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def make_param_tag(temperature: float, top_p: float) -> str:
    return f"T{tag_float(temperature)}_P{tag_float(top_p)}"


def array_from_features(features: Dict[str, float]) -> np.ndarray:
    if not isinstance(features, dict):
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    return np.asarray([float(features.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float32)


def format_feature_line(values: np.ndarray) -> str:
    items = [f"{name}:{float(value):+.6f}" for name, value in zip(FEATURE_NAMES, values)]
    return "features: " + ", ".join(items)


def format_channel_block(features: Dict[str, float], channel: str) -> str:
    return f"[{channel}] " + format_feature_line(array_from_features(features))


def build_prompt(example: Dict[str, Any]) -> str:
    instruction = (example.get("instruction") or "").strip()
    if not instruction:
        instruction = "Infer remaining useful life from bearing vibration features."

    sequence = example.get("seq")
    if isinstance(sequence, list) and sequence:
        guide = (
            "You are given a sequence of vibration features from older to newer.\n"
            "Each step contains horizontal and vertical channel features.\n"
            "Predict the remaining useful life only for the last time step.\n"
            "Return exactly one line: RUL=<value>."
        )
        lines: List[str] = []
        for step in sequence:
            if isinstance(step.get("features_horiz"), dict):
                lines.append(format_channel_block(step["features_horiz"], "HORIZ"))
            if isinstance(step.get("features_vert"), dict):
                lines.append(format_channel_block(step["features_vert"], "VERT "))
            if not lines and isinstance(step.get("features"), dict):
                lines.append(format_feature_line(array_from_features(step["features"])))
        return f"{instruction}\n\n{guide}\n\n" + ("\n".join(lines) if lines else "(no sequence features)")

    guide = "Return exactly one line: RUL=<value>."
    lines = []
    if isinstance(example.get("features_horiz"), dict):
        lines.append(format_channel_block(example["features_horiz"], "HORIZ"))
    if isinstance(example.get("features_vert"), dict):
        lines.append(format_channel_block(example["features_vert"], "VERT "))
    if not lines and isinstance(example.get("features"), dict):
        lines.append(format_feature_line(array_from_features(example["features"])))
    return f"{instruction}\n\n" + ("\n".join(lines) if lines else "(no features)") + f"\n\n{guide}"


def parse_rul(text: str) -> Optional[float]:
    match = re.search(r"RUL\s*=\s*(-?\d+(?:\.\d+)?)", text or "")
    if match:
        return float(np.clip(float(match.group(1)), 0.0, 100.0))
    fallback = re.search(r"-?\d+(?:\.\d+)?", text or "")
    if fallback:
        return float(np.clip(float(fallback.group(0)), 0.0, 100.0))
    return None


def get_time_index(example: Dict[str, Any], fallback: int) -> int:
    for key in ["TimeIndex", "time_index"]:
        if example.get(key) is not None:
            try:
                return int(example[key])
            except Exception:
                pass
    meta = example.get("meta") if isinstance(example.get("meta"), dict) else {}
    if meta.get("time_index") is not None:
        try:
            return int(meta["time_index"])
        except Exception:
            pass
    return fallback


def load_dual_channel_steps(folder: str) -> List[Dict[str, Any]]:
    bearing_name = os.path.basename(folder.rstrip("/\\"))
    data: List[Dict[str, Any]] = []
    horiz_files = sorted(glob(os.path.join(folder, "*_horiz.jsonl")))
    vert_files = sorted(glob(os.path.join(folder, "*_vert.jsonl")))

    if horiz_files and vert_files:
        with open(horiz_files[0], "r", encoding="utf-8") as fh, open(vert_files[0], "r", encoding="utf-8") as fv:
            for index, (horiz_line, vert_line) in enumerate(zip(fh, fv), start=1):
                horiz_line = horiz_line.strip()
                vert_line = vert_line.strip()
                if not horiz_line or not vert_line:
                    continue
                try:
                    horiz = json.loads(horiz_line)
                    vert = json.loads(vert_line)
                except json.JSONDecodeError:
                    continue
                time_index = get_time_index(horiz, get_time_index(vert, index))
                data.append(
                    {
                        "instruction": horiz.get("instruction") or vert.get("instruction") or "",
                        "bearing_id": horiz.get("bearing_id") or vert.get("bearing_id") or bearing_name,
                        "features_horiz": horiz.get("features", {}),
                        "features_vert": vert.get("features", {}),
                        "features": None,
                        "output": (horiz.get("output") or vert.get("output") or "").strip(),
                        "TimeIndex": time_index,
                    }
                )
        return data

    single_files = horiz_files or vert_files
    if not single_files:
        return data
    with open(single_files[0], "r", encoding="utf-8") as fp:
        for index, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            data.append(
                {
                    "instruction": row.get("instruction") or "",
                    "bearing_id": row.get("bearing_id") or bearing_name,
                    "features": row.get("features", {}),
                    "features_horiz": None,
                    "features_vert": None,
                    "output": (row.get("output") or "").strip(),
                    "TimeIndex": get_time_index(row, index),
                }
            )
    return data


def build_test_sequences(folder: str, config: InferConfig) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    steps = sorted(load_dual_channel_steps(folder), key=lambda item: int(item.get("TimeIndex", 0)))
    if not steps:
        raise RuntimeError(f"No JSONL samples found in {folder}")

    sequences: List[Dict[str, Any]] = []
    indices: List[float] = []
    for index, last in enumerate(steps):
        start = max(0, index - config.seq_max_steps + 1)
        window = steps[start : index + 1]
        sequences.append(
            {
                "instruction": last.get("instruction") or "",
                "bearing_id": last.get("bearing_id"),
                "seq": [
                    {
                        "features_horiz": step.get("features_horiz"),
                        "features_vert": step.get("features_vert"),
                        "features": step.get("features"),
                        "TimeIndex": step.get("TimeIndex"),
                    }
                    for step in window
                ],
                "output": last.get("output") or "",
            }
        )
        indices.append(float(last.get("TimeIndex", index + 1)))
    return sequences, np.asarray(indices, dtype=float)


def step_to_vector(step: Dict[str, Any], input_dim: int) -> np.ndarray:
    horiz = array_from_features(step.get("features_horiz") or {})
    vert = array_from_features(step.get("features_vert") or {})
    values = np.concatenate([horiz, vert], axis=0).astype(np.float32)
    if values.shape[0] < input_dim:
        values = np.pad(values, (0, input_dim - values.shape[0]), mode="constant")
    return values[:input_dim]


def build_u_seq_and_mask(example: Dict[str, Any], config: InferConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    u_seq = np.zeros((config.seq_max_steps, config.dynamics_input_dim), dtype=np.float32)
    u_mask = np.zeros((config.seq_max_steps,), dtype=np.float32)
    for t, step in enumerate(example.get("seq", [])[: config.seq_max_steps]):
        u_seq[t] = step_to_vector(step, config.dynamics_input_dim)
        u_mask[t] = 1.0
    return torch.from_numpy(u_seq).unsqueeze(0), torch.from_numpy(u_mask).unsqueeze(0)


class DegradationDynamics(nn.Module):
    def __init__(self, in_dim: int, state_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, state_dim))
        self.softplus = nn.Softplus()

    def forward(self, u_seq: torch.Tensor, u_mask: torch.Tensor) -> torch.Tensor:
        rates = self.softplus(self.net(u_seq))
        return (rates * u_mask.unsqueeze(-1)).sum(dim=1)


def get_base_layer(module: nn.Module) -> nn.Module:
    if hasattr(module, "get_base_layer") and callable(module.get_base_layer):
        return module.get_base_layer()
    return getattr(module, "base_layer", module)


def get_active_adapters(module: nn.Module) -> List[str]:
    adapters = getattr(module, "active_adapters", None)
    if isinstance(adapters, (list, tuple)):
        return list(adapters)
    adapter = getattr(module, "active_adapter", None)
    return [adapter] if isinstance(adapter, str) else ["default"]


def get_lora_dropout(module: nn.Module, adapter: str) -> nn.Module:
    dropout = getattr(module, "lora_dropout", None)
    if isinstance(dropout, nn.ModuleDict):
        return dropout.get(adapter, dropout.get("default", nn.Identity()))
    if isinstance(dropout, dict):
        return dropout.get(adapter, dropout.get("default", nn.Identity()))
    if isinstance(dropout, nn.Module):
        return dropout
    return nn.Identity()


def get_lora_scaling(module: nn.Module, adapter: str) -> float:
    scaling = getattr(module, "scaling", None)
    if isinstance(scaling, dict) and adapter in scaling:
        return float(scaling[adapter])
    if isinstance(scaling, (int, float)):
        return float(scaling)
    return 1.0


def patch_lora_output_gating(
    model: nn.Module,
    state_dim: int,
    target_suffixes: Tuple[str, ...],
    exclude_keywords: Tuple[str, ...] = ("vision_tower", "vision_model", "vision_encoder"),
) -> Dict[str, nn.Module]:
    patched: Dict[str, nn.Module] = {}
    for name, module in model.named_modules():
        if exclude_keywords and any(keyword in name for keyword in exclude_keywords):
            continue
        if not any(name.endswith(suffix) for suffix in target_suffixes):
            continue
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        if hasattr(module, "_original_forward_state_gated"):
            patched[name] = module
            continue

        base = get_base_layer(module)
        out_features = getattr(base, "out_features", None)
        if out_features is None:
            try:
                adapter_name = next(iter(module.lora_B.keys()))
                out_features = int(module.lora_B[adapter_name].weight.shape[0])
            except Exception:
                continue

        adapter_name = next(iter(module.lora_A.keys()))
        ref_weight = module.lora_A[adapter_name].weight
        gate_projection = nn.Linear(state_dim, out_features, bias=True).to(ref_weight.device, dtype=ref_weight.dtype)
        module.add_module("_state_gate_projection", gate_projection)
        module._state_gate_activation = nn.Sigmoid()
        module._state_context = None

        def gated_forward(self, x: torch.Tensor, *args, **kwargs):
            base_layer = get_base_layer(self)
            result = base_layer(x, *args, **kwargs) if callable(base_layer) else base_layer(x)
            state = getattr(self, "_state_context", None)
            if state is None or getattr(self, "disable_adapters", False) or getattr(self, "merged", False):
                return result

            gate_layer = getattr(self, "_state_gate_projection")
            state = state.to(device=gate_layer.weight.device, dtype=gate_layer.weight.dtype, non_blocking=True)
            gate = self._state_gate_activation(gate_layer(state))

            for adapter in get_active_adapters(self):
                if adapter not in self.lora_A or adapter not in self.lora_B:
                    continue
                lora_a = self.lora_A[adapter]
                lora_b = self.lora_B[adapter]
                dropped = get_lora_dropout(self, adapter)(x).to(dtype=lora_a.weight.dtype)
                lora_out = lora_b(lora_a(dropped)) * get_lora_scaling(self, adapter)
                gate_view = gate.unsqueeze(1) if lora_out.dim() == 3 and gate.dim() == 2 else gate
                result = result + (lora_out * gate_view.to(dtype=lora_out.dtype)).to(dtype=result.dtype)
            return result

        module._original_forward_state_gated = module.forward
        module.forward = gated_forward.__get__(module, module.__class__)
        patched[name] = module
    print(f"State-conditioned LoRA gates patched: {len(patched)} modules")
    return patched


def set_state_context(patched: Dict[str, nn.Module], state: Optional[torch.Tensor]) -> None:
    for module in patched.values():
        module._state_context = state


def load_state_conditioned_checkpoint(path: str, dynamics: DegradationDynamics, patched: Dict[str, nn.Module]) -> Dict[str, Any]:
    info = {"checkpoint_found": False, "dynamics_loaded": False, "gates_loaded": 0, "meta": {}}
    if not path or not os.path.isfile(path):
        return info

    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        return info
    info["checkpoint_found"] = True
    info["meta"] = checkpoint.get("meta", {}) if isinstance(checkpoint.get("meta"), dict) else {}

    dynamics_state = checkpoint.get("dynamics_state_dict") or checkpoint.get("dyn_state_dict")
    if isinstance(dynamics_state, dict):
        try:
            dynamics.load_state_dict(dynamics_state, strict=True)
            info["dynamics_loaded"] = True
        except Exception as exc:
            print(f"Failed to load dynamics state: {exc}")

    gate_state = checkpoint.get("gate_state_dict")
    if isinstance(gate_state, dict):
        loaded = 0
        for name, module in patched.items():
            gate = getattr(module, "_state_gate_projection", None)
            if gate is not None and name in gate_state:
                try:
                    gate.load_state_dict(gate_state[name], strict=True)
                    loaded += 1
                except Exception:
                    pass
        info["gates_loaded"] = loaded
    return info


def embedding_device(model: nn.Module) -> torch.device:
    try:
        embeddings = model.get_input_embeddings()
        if embeddings is not None and hasattr(embeddings, "weight"):
            return embeddings.weight.device
    except Exception:
        pass
    return next(model.parameters()).device


class PromptCache:
    def __init__(self):
        self.cache: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}

    def encode(self, tokenizer, text: str, max_len: int) -> Dict[str, torch.Tensor]:
        key = (hash(text), max_len)
        if key not in self.cache:
            self.cache[key] = tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=False,
                truncation=True,
                max_length=max_len,
            )
        return self.cache[key]


class StateConditionedRunner:
    def __init__(self, config: InferConfig, adapter_dir: str, state_checkpoint: str, tokenizer):
        if not os.path.isdir(adapter_dir):
            raise RuntimeError(f"Adapter directory not found: {adapter_dir}")

        dtype = preferred_compute_dtype()
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=config.load_in_4bit,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
        )
        base = AutoModelForCausalLM.from_pretrained(
            config.base_model,
            quantization_config=bnb_config if config.load_in_4bit else None,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
        base.config.use_cache = True
        self.model = PeftModel.from_pretrained(base, adapter_dir)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = embedding_device(self.model)
        self.patched = patch_lora_output_gating(self.model, config.dynamics_state_dim, config.lora_targets)
        self.dynamics = DegradationDynamics(
            config.dynamics_input_dim,
            config.dynamics_state_dim,
            config.dynamics_hidden_dim,
        ).cpu().eval()
        self.checkpoint_info = load_state_conditioned_checkpoint(state_checkpoint, self.dynamics, self.patched)
        print(
            "Runner loaded: "
            f"adapter={adapter_dir}, dynamics_loaded={self.checkpoint_info['dynamics_loaded']}, "
            f"gates_loaded={self.checkpoint_info['gates_loaded']}"
        )

    @torch.no_grad()
    def generate(self, example: Dict[str, Any], tokens: Dict[str, torch.Tensor], config: InferConfig) -> torch.Tensor:
        state = None
        if self.checkpoint_info.get("dynamics_loaded") and self.checkpoint_info.get("gates_loaded", 0) > 0:
            u_seq, u_mask = build_u_seq_and_mask(example, config)
            state = self.dynamics(u_seq.cpu(), u_mask.cpu())
        set_state_context(self.patched, state)
        try:
            encoded = {key: value.to(self.device) for key, value in tokens.items() if hasattr(value, "to")}
            return self.model.generate(
                **encoded,
                max_new_tokens=config.max_new_tokens,
                do_sample=True,
                temperature=config.temperature,
                top_p=config.top_p,
                num_return_sequences=config.obs_samples,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        finally:
            set_state_context(self.patched, None)


def count_nonempty_lines(path: str) -> int:
    with open(path, "r", encoding="utf-8") as fp:
        return sum(1 for line in fp if line.strip())


def build_failure_index(test_root: str) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for folder in sorted(path for path in glob(os.path.join(test_root, "Bearing*")) if os.path.isdir(path)):
        bearing_name = os.path.basename(folder.rstrip("/\\"))
        files = sorted(glob(os.path.join(folder, "*_horiz.jsonl"))) + sorted(glob(os.path.join(folder, "*_vert.jsonl")))
        if files:
            result[bearing_name] = max(count_nonempty_lines(path) for path in files)
    return result


def trailing_sma(values: List[float], window: int) -> List[float]:
    if window <= 1:
        return [float(v) for v in values]
    result: List[float] = []
    buffer: List[float] = []
    running_sum = 0.0
    for value in values:
        value = float(value)
        buffer.append(value)
        running_sum += value
        if len(buffer) > window:
            running_sum -= buffer.pop(0)
        result.append(running_sum / len(buffer))
    return result


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted) & (actual > 0)
    if not np.any(mask):
        return {"N": 0, "rmse": np.nan, "mse": np.nan, "mae": np.nan, "score": np.nan}
    actual = actual[mask]
    predicted = predicted[mask]
    error = actual - predicted
    mse = float(np.mean(error**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(error)))
    relative = np.clip((error / np.maximum(actual, 1e-12)) * 100.0, -2000.0, 2000.0)
    score_terms = np.empty_like(relative)
    early = relative <= 0.0
    score_terms[early] = np.exp(-np.log(0.5) * (relative[early] / 5.0))
    score_terms[~early] = np.exp(np.log(0.5) * (relative[~early] / 20.0))
    return {"N": int(actual.size), "rmse": rmse, "mse": mse, "mae": mae, "score": float(np.mean(score_terms))}


def normalize_epoch_tag(tag: str) -> str:
    tag = str(tag).strip().lower()
    if tag == "last":
        return "last"
    if re.fullmatch(r"\d+", tag):
        return f"epoch{tag}"
    return tag


def discover_checkpoints(config: InferConfig) -> List[Dict[str, str]]:
    group_dir = os.path.join(config.checkpoint_root, f"group_{config.group_key}")
    if not os.path.isdir(group_dir):
        raise RuntimeError(f"Group checkpoint directory not found: {group_dir}")
    items: List[Dict[str, str]] = []
    for folder in sorted(path for path in glob(os.path.join(group_dir, "*")) if os.path.isdir(path)):
        tag = os.path.basename(folder.rstrip("/\\"))
        adapter_dir = os.path.join(folder, "adapter_last")
        state_path = os.path.join(folder, "state_conditioned_adapter.pt")
        if not os.path.isfile(state_path):
            legacy = os.path.join(folder, "statecond_adapter.pt")
            state_path = legacy if os.path.isfile(legacy) else state_path
        if os.path.isdir(adapter_dir):
            items.append({"tag": tag, "adapter_dir": adapter_dir, "state_path": state_path})

    selected = {normalize_epoch_tag(tag) for tag in config.epochs} if config.epochs else set()
    if selected:
        items = [item for item in items if normalize_epoch_tag(item["tag"]) in selected]
    return items


def test_folders(test_root: str) -> List[str]:
    folders = sorted(path for path in glob(os.path.join(test_root, "Bearing*")) if os.path.isdir(path))
    if folders:
        return folders
    if glob(os.path.join(test_root, "*.jsonl")):
        return [test_root]
    return []


def run_one_bearing(
    folder: str,
    runner: StateConditionedRunner,
    tokenizer,
    config: InferConfig,
    adapter_label: str,
    param_tag: str,
    failure_index: Dict[str, int],
    prompt_cache: PromptCache,
) -> List[Dict[str, Any]]:
    bearing_name = os.path.basename(folder.rstrip("/\\"))
    save_dir = os.path.join(config.output_dir, param_tag, adapter_label, bearing_name)
    os.makedirs(save_dir, exist_ok=True)

    samples, time_index = build_test_sequences(folder, config)
    raw_predictions: List[float] = []
    per_step_samples: List[List[Optional[float]]] = []

    for example in tqdm(samples, desc=f"{adapter_label}:{bearing_name}", leave=False):
        prompt = build_prompt(example).rstrip() + "\n"
        tokens = prompt_cache.encode(tokenizer, prompt, config.max_len)
        output = runner.generate(example, tokens, config)
        start = tokens["input_ids"].shape[1]
        values: List[Optional[float]] = []
        for row in range(output.shape[0]):
            text = tokenizer.decode(output[row][start:], skip_special_tokens=True).strip()
            values.append(parse_rul(text))
        per_step_samples.append(values.copy())
        valid = [value for value in values if value is not None]
        prediction = min(valid) if valid else (raw_predictions[-1] if raw_predictions else 0.0)
        raw_predictions.append(float(np.clip(prediction, 0.0, 100.0)))

    smoothed = trailing_sma(raw_predictions, config.smoothing_window)
    df = pd.DataFrame(
        {
            "time_index": time_index[: len(smoothed)].astype(float),
            "rul_pred_raw": np.asarray(smoothed, dtype=float)[: len(time_index)],
        }
    )

    failure_time = float(failure_index.get(bearing_name, int(np.nanmax(time_index))))
    steps_to_fail = np.maximum(0.0, failure_time - df["time_index"].to_numpy(dtype=float))
    df["rul_gt_raw"] = 100.0 * steps_to_fail / max(failure_time, 1e-9)
    df["rul_pred_norm"] = df["rul_pred_raw"] / 100.0
    df["rul_gt_norm"] = df["rul_gt_raw"] / 100.0

    df.to_csv(os.path.join(save_dir, "rul_observed_full_raw.csv"), index=False)
    with open(os.path.join(save_dir, "obs_perstep.jsonl"), "w", encoding="utf-8") as fp:
        for ti, values in zip(df["time_index"].tolist(), per_step_samples):
            fp.write(json.dumps({"time_index": float(ti), "samples": values}) + "\n")

    metrics_raw = compute_metrics(df["rul_gt_raw"].to_numpy(), df["rul_pred_raw"].to_numpy())
    metrics_norm = compute_metrics(df["rul_gt_norm"].to_numpy(), df["rul_pred_norm"].to_numpy())

    payload_raw = {
        "adapter": adapter_label,
        "bearing": bearing_name,
        "status": "ok",
        "scale": "raw_0_100",
        "temperature": config.temperature,
        "top_p": config.top_p,
        "param_tag": param_tag,
        "failure_time": failure_time,
        "dynamics_loaded": bool(runner.checkpoint_info.get("dynamics_loaded")),
        "gates_loaded": int(runner.checkpoint_info.get("gates_loaded", 0)),
        **metrics_raw,
    }
    payload_norm = {
        "adapter": adapter_label,
        "bearing": bearing_name,
        "status": "ok",
        "scale": "norm_0_1",
        "temperature": config.temperature,
        "top_p": config.top_p,
        "param_tag": param_tag,
        "failure_time": failure_time,
        "dynamics_loaded": bool(runner.checkpoint_info.get("dynamics_loaded")),
        "gates_loaded": int(runner.checkpoint_info.get("gates_loaded", 0)),
        **metrics_norm,
    }

    with open(os.path.join(save_dir, "metrics_raw.json"), "w", encoding="utf-8") as fp:
        json.dump(payload_raw, fp, indent=2)
    with open(os.path.join(save_dir, "metrics_norm.json"), "w", encoding="utf-8") as fp:
        json.dump(payload_norm, fp, indent=2)

    plot_prediction(df, payload_raw, save_dir, normalized=False)
    plot_prediction(df, payload_norm, save_dir, normalized=True)
    return [payload_raw, payload_norm]


def plot_prediction(df: pd.DataFrame, payload: Dict[str, Any], save_dir: str, normalized: bool) -> None:
    x = df["time_index"].to_numpy(dtype=float)
    if normalized:
        pred = df["rul_pred_norm"].to_numpy(dtype=float)
        gt = df["rul_gt_norm"].to_numpy(dtype=float)
        ylabel = "RUL (0-1)"
        ylim = (-0.05, 1.05)
        filename = "plot_rul_norm_min.png"
        rmse_format = f"{payload['rmse']:.4f}"
    else:
        pred = df["rul_pred_raw"].to_numpy(dtype=float)
        gt = df["rul_gt_raw"].to_numpy(dtype=float)
        ylabel = "RUL (0-100)"
        ylim = (-5, 105)
        filename = "plot_rul_raw_min.png"
        rmse_format = f"{payload['rmse']:.2f}"

    gate_label = "state-gated" if payload.get("dynamics_loaded") and payload.get("gates_loaded", 0) > 0 else "no-gate"
    plt.figure(figsize=(9, 4.5))
    plt.plot(x, pred, linewidth=2, label=f"Pred-min ({gate_label}, RMSE={rmse_format}, Score={payload['score']:.4f})")
    plt.plot(x, gt, linestyle="--", linewidth=2, label="Ground truth")
    plt.ylim(*ylim)
    plt.xlabel("Time index")
    plt.ylabel(ylabel)
    plt.title(f"{payload['adapter']}:{payload['bearing']} - {payload['param_tag']}")
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, filename), dpi=150)
    plt.close()


def main() -> None:
    config = parse_args()
    setup_seed(config.seed)
    os.makedirs(config.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(config.base_model, use_fast=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    elif tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"eos_token": "<|eos|>"})
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    tokenizer.model_max_length = config.max_len

    folders = test_folders(config.test_root)
    if not folders:
        raise RuntimeError(f"No Bearing* folders or JSONL files found in {config.test_root}")

    checkpoints = discover_checkpoints(config)
    if not checkpoints:
        raise RuntimeError("No selected checkpoints were found.")

    failure_index = build_failure_index(config.test_root)
    prompt_cache = PromptCache()
    all_rows: List[Dict[str, Any]] = []
    param_tag = make_param_tag(config.temperature, config.top_p)

    for checkpoint in checkpoints:
        adapter_label = f"group_{config.group_key}_{checkpoint['tag']}"
        runner = StateConditionedRunner(config, checkpoint["adapter_dir"], checkpoint["state_path"], tokenizer)
        for folder in folders:
            rows = run_one_bearing(folder, runner, tokenizer, config, adapter_label, param_tag, failure_index, prompt_cache)
            all_rows.extend(rows)
        if config.no_cache:
            del runner
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = pd.DataFrame(all_rows)
    summary_csv = os.path.join(config.output_dir, "summary_all_rows.csv")
    summary_json = os.path.join(config.output_dir, "summary_all_rows.json")
    summary.to_csv(summary_csv, index=False)
    with open(summary_json, "w", encoding="utf-8") as fp:
        json.dump(all_rows, fp, indent=2)
    print(f"Summary saved: {summary_csv}")
    print(f"Summary saved: {summary_json}")


if __name__ == "__main__":
    main()
