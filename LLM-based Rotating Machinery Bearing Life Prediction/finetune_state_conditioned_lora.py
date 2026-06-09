#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
State-conditioned LoRA fine-tuning for sequence-to-one RUL prediction.

This script is a public framework template. It removes project-specific paths,
model names, and private experiment identifiers. The core method is preserved:

1. Load dual-channel vibration feature sequences from JSONL files.
2. Convert each sequence window into a text prompt for causal LM fine-tuning.
3. Train a PEFT LoRA adapter.
4. Encode the same numerical sequence using a lightweight dynamics encoder.
5. Use the encoded degradation state to gate LoRA outputs inside selected modules.
6. Add an optional auxiliary RUL regression head from hidden representations.

Expected data layout:

    data/train/Bearing1_1/Bearing1_1_horiz.jsonl
    data/train/Bearing1_1/Bearing1_1_vert.jsonl
    data/train/Bearing1_2/Bearing1_2_horiz.jsonl
    data/train/Bearing1_2/Bearing1_2_vert.jsonl

Each JSONL row should contain:

    {
      "instruction": "Infer remaining useful life from vibration features.",
      "features": {
        "ht_amp_rms": 0.0,
        "fd_rms_050_150": 0.0,
        "fd_rms_BPFO": 0.0,
        "fd_rms_BALL_BPFI": 0.0,
        "fd_rms_HF1": 0.0,
        "fd_rms_HF2": 0.0
      },
      "output": "RUL=75.000"
    }
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from glob import glob
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)


FEATURE_NAMES = [
    "ht_amp_rms",
    "fd_rms_050_150",
    "fd_rms_BPFO",
    "fd_rms_BALL_BPFI",
    "fd_rms_HF1",
    "fd_rms_HF2",
]

RUL_PREFIX = "RUL="
NUM_RE = r"-?\d+(?:\.\d+)?"
RUL_PATTERN = re.compile(rf"RUL\s*=\s*({NUM_RE})")
FIRST_NUMBER_PATTERN = re.compile(NUM_RE)


@dataclass
class TrainConfig:
    base_model: str
    train_root: str
    output_dir: str
    seed: int = 42
    max_len: int = 2500
    batch_size: int = 4
    grad_accum: int = 8
    epochs: int = 10
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.01
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    log_every: int = 10
    seq_max_steps: int = 10
    merge_all_bearings: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.01
    lora_targets: Tuple[str, ...] = ("q_proj", "k_proj")
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    feature_dim_per_channel: int = 6
    dynamics_state_dim: int = 64
    dynamics_hidden_dim: int = 128
    lambda_rul_reg: float = 1.0
    rul_scale_mode: str = "none"
    snapshot_epochs: Tuple[int, ...] = ()
    save_last_snapshot: bool = True
    trace_gating: bool = False
    trace_every_steps: int = 100
    trace_max_rows: int = 200000

    @property
    def dynamics_input_dim(self) -> int:
        return self.feature_dim_per_channel * 2


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Fine-tune a state-conditioned LoRA RUL model.")
    parser.add_argument("--base-model", required=True, help="Base causal LM path or model identifier.")
    parser.add_argument("--train-root", required=True, help="Root directory containing Bearing* training folders.")
    parser.add_argument("--output-dir", required=True, help="Directory for adapters, checkpoints, and logs.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-len", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seq-max-steps", type=int, default=10)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.01)
    parser.add_argument("--lora-targets", type=str, default="q_proj,k_proj")
    parser.add_argument("--dynamics-state-dim", type=int, default=64)
    parser.add_argument("--dynamics-hidden-dim", type=int, default=128)
    parser.add_argument("--lambda-rul-reg", type=float, default=1.0)
    parser.add_argument("--rul-scale-mode", choices=["none", "percent01", "log1p", "sqrt"], default="none")
    parser.add_argument("--no-merge-all", action="store_true", help="Train one adapter per bearing group.")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit loading.")
    parser.add_argument("--snapshot-epochs", type=str, default="", help="Comma-separated epoch numbers to snapshot.")
    parser.add_argument("--trace-gating", action="store_true", help="Save gate statistics to CSV.")
    parser.add_argument("--trace-every-steps", type=int, default=100)
    args = parser.parse_args()

    snapshot_epochs = tuple(
        int(x.strip()) for x in args.snapshot_epochs.split(",") if x.strip().isdigit()
    )

    return TrainConfig(
        base_model=args.base_model,
        train_root=args.train_root,
        output_dir=args.output_dir,
        seed=args.seed,
        max_len=args.max_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seq_max_steps=args.seq_max_steps,
        merge_all_bearings=not args.no_merge_all,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=tuple(x.strip() for x in args.lora_targets.split(",") if x.strip()),
        load_in_4bit=not args.no_4bit,
        dynamics_state_dim=args.dynamics_state_dim,
        dynamics_hidden_dim=args.dynamics_hidden_dim,
        lambda_rul_reg=args.lambda_rul_reg,
        rul_scale_mode=args.rul_scale_mode,
        snapshot_epochs=snapshot_epochs,
        trace_gating=args.trace_gating,
        trace_every_steps=args.trace_every_steps,
    )


def preferred_compute_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def setup_seed(seed: int) -> None:
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def array_from_features(features: Dict[str, float]) -> np.ndarray:
    if not isinstance(features, dict):
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    return np.asarray([float(features.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float32)


def format_feature_line(values: np.ndarray) -> str:
    items = [f"{name}:{float(value):+.6f}" for name, value in zip(FEATURE_NAMES, values)]
    return "features: " + ", ".join(items)


def format_channel_block(features: Dict[str, float], channel: str) -> str:
    return f"[{channel}] " + format_feature_line(array_from_features(features))


def step_to_vector(step: Dict[str, Any], input_dim: int) -> np.ndarray:
    horiz = array_from_features(step.get("features_horiz") or {})
    vert = array_from_features(step.get("features_vert") or {})
    values = np.concatenate([horiz, vert], axis=0).astype(np.float32)
    if values.shape[0] < input_dim:
        values = np.pad(values, (0, input_dim - values.shape[0]), mode="constant")
    return values[:input_dim]


def parse_rul(text: str) -> Optional[float]:
    if not text:
        return None
    match = RUL_PATTERN.search(text)
    if match:
        return float(match.group(1))
    fallback = FIRST_NUMBER_PATTERN.search(text)
    return float(fallback.group(0)) if fallback else None


def format_target(example: Dict[str, Any]) -> str:
    value = parse_rul(str(example.get("output") or ""))
    if value is None:
        return ""
    value = float(np.clip(value, 0.0, 100.0))
    return f"{RUL_PREFIX}{value:.3f}"


def scale_rul(value: Optional[float], mode: str) -> Optional[float]:
    if value is None:
        return None
    value = float(np.clip(value, 0.0, 100.0))
    if mode == "percent01":
        return value / 100.0
    if mode == "log1p":
        return float(np.log1p(value))
    if mode == "sqrt":
        return float(np.sqrt(value))
    return value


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
        block = "\n".join(lines) if lines else "(no sequence features)"
        return f"{instruction}\n\n{guide}\n\n{block}"

    guide = "Return exactly one line: RUL=<value>."
    lines = []
    if isinstance(example.get("features_horiz"), dict):
        lines.append(format_channel_block(example["features_horiz"], "HORIZ"))
    if isinstance(example.get("features_vert"), dict):
        lines.append(format_channel_block(example["features_vert"], "VERT "))
    if not lines and isinstance(example.get("features"), dict):
        lines.append(format_feature_line(array_from_features(example["features"])))
    block = "\n".join(lines) if lines else "(no features)"
    return f"{instruction}\n\n{block}\n\n{guide}"


def load_dual_channel_steps(folders: Iterable[str]) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    for folder in folders:
        bearing_name = os.path.basename(folder.rstrip("/\\"))
        horiz_files = sorted(glob(os.path.join(folder, "*_horiz.jsonl")))
        vert_files = sorted(glob(os.path.join(folder, "*_vert.jsonl")))

        if horiz_files and vert_files:
            with open(horiz_files[0], "r", encoding="utf-8") as fh, open(vert_files[0], "r", encoding="utf-8") as fv:
                for horiz_line, vert_line in zip(fh, fv):
                    horiz_line = horiz_line.strip()
                    vert_line = vert_line.strip()
                    if not horiz_line or not vert_line:
                        continue
                    try:
                        horiz = json.loads(horiz_line)
                        vert = json.loads(vert_line)
                    except json.JSONDecodeError:
                        continue
                    data.append(
                        {
                            "instruction": horiz.get("instruction") or vert.get("instruction") or "",
                            "bearing_id": horiz.get("bearing_id") or vert.get("bearing_id") or bearing_name,
                            "features_horiz": horiz.get("features", {}),
                            "features_vert": vert.get("features", {}),
                            "output": (horiz.get("output") or vert.get("output") or "").strip(),
                        }
                    )
        else:
            single_files = horiz_files or vert_files
            if not single_files:
                continue
            with open(single_files[0], "r", encoding="utf-8") as fp:
                for line in fp:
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
                            "output": (row.get("output") or "").strip(),
                        }
                    )
    return data


class RulJsonlDataset(torch.utils.data.Dataset):
    def __init__(self, folders: Iterable[str], tokenizer, config: TrainConfig):
        self.tokenizer = tokenizer
        self.config = config
        raw_steps = load_dual_channel_steps(folders)
        if not raw_steps:
            raise RuntimeError("No JSONL samples were found. Check the training root and file names.")

        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for item in raw_steps:
            grouped.setdefault(str(item.get("bearing_id", "UNKNOWN")), []).append(item)

        samples: List[Dict[str, Any]] = []
        for bearing_id, steps in grouped.items():
            for index, last_step in enumerate(steps):
                if format_target(last_step) == "":
                    continue
                start = max(0, index - config.seq_max_steps + 1)
                window = steps[start : index + 1]
                samples.append(
                    {
                        "instruction": last_step.get("instruction") or "",
                        "bearing_id": bearing_id,
                        "seq": [
                            {
                                "features_horiz": step.get("features_horiz"),
                                "features_vert": step.get("features_vert"),
                                "features": step.get("features"),
                            }
                            for step in window
                        ],
                        "output": last_step.get("output") or "",
                    }
                )

        if not samples:
            raise RuntimeError("No labeled sequence-to-one samples were constructed.")
        self.samples = samples
        print(f"Dataset: raw_steps={len(raw_steps)}, seq_samples={len(samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        example = self.samples[index]
        prompt = build_prompt(example).rstrip() + "\n"
        target = format_target(example)
        answer = " " + target + self.tokenizer.eos_token

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        answer_ids = self.tokenizer(answer, add_special_tokens=False).input_ids

        total_len = len(prompt_ids) + len(answer_ids)
        truncated = int(total_len > self.config.max_len)
        if total_len > self.config.max_len:
            keep_answer = answer_ids[-min(len(answer_ids), self.config.max_len) :]
            max_prompt_len = self.config.max_len - len(keep_answer)
            keep_prompt = prompt_ids[-max(0, max_prompt_len) :]
            input_ids = keep_prompt + keep_answer
            answer_len = len(keep_answer)
            dropped_prompt = len(prompt_ids) - len(keep_prompt)
        else:
            input_ids = prompt_ids + answer_ids
            answer_len = len(answer_ids)
            dropped_prompt = 0

        answer_start = len(input_ids) - answer_len
        labels = [-100] * answer_start + input_ids[answer_start:]

        u_seq = np.zeros((self.config.seq_max_steps, self.config.dynamics_input_dim), dtype=np.float32)
        u_mask = np.zeros((self.config.seq_max_steps,), dtype=np.float32)
        for t, step in enumerate(example.get("seq", [])[: self.config.seq_max_steps]):
            u_seq[t] = step_to_vector(step, self.config.dynamics_input_dim)
            u_mask[t] = 1.0

        rul_value = parse_rul(target)
        scaled = scale_rul(rul_value, self.config.rul_scale_mode)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            "u_seq": torch.tensor(u_seq, dtype=torch.float32),
            "u_mask": torch.tensor(u_mask, dtype=torch.float32),
            "answer_start_idx": torch.tensor(answer_start, dtype=torch.long),
            "answer_len": torch.tensor(answer_len, dtype=torch.long),
            "has_rul": torch.tensor(1 if scaled is not None else 0, dtype=torch.long),
            "target_rul_scaled": torch.tensor(float(scaled or 0.0), dtype=torch.float32),
            "pre_total_len": torch.tensor(total_len, dtype=torch.long),
            "final_seq_len": torch.tensor(len(input_ids), dtype=torch.long),
            "truncated": torch.tensor(truncated, dtype=torch.long),
            "dropped_prompt": torch.tensor(dropped_prompt, dtype=torch.long),
        }


class LeftPadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        out: Dict[str, List[torch.Tensor]] = {
            "input_ids": [],
            "labels": [],
            "attention_mask": [],
            "u_seq": [],
            "u_mask": [],
            "answer_start_idx": [],
            "answer_len": [],
            "has_rul": [],
            "target_rul_scaled": [],
            "pre_total_len": [],
            "final_seq_len": [],
            "truncated": [],
            "dropped_prompt": [],
        }
        for item in batch:
            pad = max_len - len(item["input_ids"])
            out["input_ids"].append(torch.cat([torch.full((pad,), self.pad_token_id, dtype=torch.long), item["input_ids"]]))
            out["labels"].append(torch.cat([torch.full((pad,), -100, dtype=torch.long), item["labels"]]))
            out["attention_mask"].append(torch.cat([torch.zeros(pad, dtype=torch.long), item["attention_mask"]]))
            out["u_seq"].append(item["u_seq"])
            out["u_mask"].append(item["u_mask"])
            out["answer_start_idx"].append(item["answer_start_idx"] + pad)
            for key in [
                "answer_len",
                "has_rul",
                "target_rul_scaled",
                "pre_total_len",
                "final_seq_len",
                "truncated",
                "dropped_prompt",
            ]:
                out[key].append(item[key])
        return {key: torch.stack(value, dim=0) for key, value in out.items()}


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
            if getattr(self, "disable_adapters", False) or getattr(self, "merged", False):
                return result
            state = getattr(self, "_state_context", None)
            if state is None:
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


class GateTraceLogger:
    def __init__(self, csv_path: str, max_rows: int):
        self.csv_path = csv_path
        self.max_rows = max_rows
        self.rows: List[Dict[str, Any]] = []

    def add(self, row: Dict[str, Any]) -> None:
        if len(self.rows) < self.max_rows:
            self.rows.append(row)

    def flush(self) -> None:
        if not self.rows:
            return
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        print(f"Gate trace saved: {self.csv_path}")


class StateConditionedLoRAWrapper(nn.Module):
    def __init__(
        self,
        peft_model: nn.Module,
        dynamics: nn.Module,
        patched_modules: Dict[str, nn.Module],
        hidden_size: int,
        config: TrainConfig,
    ):
        super().__init__()
        self.base = peft_model
        self.dynamics = dynamics
        self.patched_modules = patched_modules
        self.config_values = config
        self.rul_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.LayerNorm(hidden_size * 2),
            nn.GELU(),
            nn.Dropout(0.01),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.01),
            nn.Linear(hidden_size, 1),
        )

    @property
    def config(self):
        return getattr(self.base, "config", None)

    def gradient_checkpointing_enable(self, *args, **kwargs):
        if hasattr(self.base, "gradient_checkpointing_enable"):
            return self.base.gradient_checkpointing_enable(*args, **kwargs)

    def enable_input_require_grads(self, *args, **kwargs):
        if hasattr(self.base, "enable_input_require_grads"):
            return self.base.enable_input_require_grads(*args, **kwargs)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        u_seq=None,
        u_mask=None,
        answer_start_idx=None,
        answer_len=None,
        has_rul=None,
        target_rul_scaled=None,
        **kwargs,
    ):
        state = None
        if u_seq is not None and u_mask is not None:
            dynamics_device = next(self.dynamics.parameters()).device
            state = self.dynamics(u_seq.to(dynamics_device), u_mask.to(dynamics_device))
        set_state_context(self.patched_modules, state)

        outputs = self.base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            **kwargs,
        )
        lm_loss = outputs.loss
        reg_loss = torch.tensor(0.0, device=lm_loss.device)

        if has_rul is not None and target_rul_scaled is not None and answer_start_idx is not None:
            hidden = outputs.hidden_states[-1]
            batch_size, seq_len, _ = hidden.shape
            positions = torch.arange(seq_len, device=hidden.device).view(1, seq_len)
            prompt_end = answer_start_idx.clamp(min=1, max=seq_len)
            prompt_mask = (positions < prompt_end.view(-1, 1)) & (attention_mask > 0)
            answer_end = torch.clamp(answer_start_idx + answer_len.clamp(min=1), max=seq_len)
            answer_mask = (positions >= answer_start_idx.view(-1, 1)) & (positions < answer_end.view(-1, 1))
            span_mask = prompt_mask.clone()
            missing_prompt = ~span_mask.any(dim=1)
            if bool(missing_prompt.any()):
                span_mask[missing_prompt] = answer_mask[missing_prompt]

            pooled = (hidden * span_mask.float().unsqueeze(-1)).sum(dim=1)
            pooled = pooled / span_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            valid = has_rul > 0
            if bool(valid.any()):
                prediction = self.rul_head(pooled[valid]).squeeze(-1).float()
                target = target_rul_scaled[valid].float()
                reg_loss = torch.nn.functional.huber_loss(prediction, target, delta=1.0, reduction="mean")

        outputs.loss = lm_loss + self.config_values.lambda_rul_reg * reg_loss
        return outputs


def infer_hidden_size(model: nn.Module, tokenizer) -> int:
    config = getattr(model, "config", None)
    for attr in ["hidden_size", "n_embd", "d_model"]:
        value = getattr(config, attr, None)
        if value:
            return int(value)
    text_config = getattr(config, "text_config", None)
    for attr in ["hidden_size", "n_embd", "d_model"]:
        value = getattr(text_config, attr, None)
        if value:
            return int(value)

    device = next(model.parameters()).device
    token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    input_ids = torch.tensor([[token_id]], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
    return int(outputs.hidden_states[-1].shape[-1])


def group_bearing_folders(root: str) -> Dict[str, List[str]]:
    folders = sorted(path for path in glob(os.path.join(root, "Bearing*")) if os.path.isdir(path))
    groups: Dict[str, List[str]] = {}
    for folder in folders:
        key = os.path.basename(folder).split("_")[0]
        groups.setdefault(key, []).append(folder)
    return groups


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    state = {}
    for key, value in model.state_dict().items():
        lower = key.lower()
        if "lora_" in lower or ".lora_a" in lower or ".lora_b" in lower:
            state[key] = value.detach().cpu()
    return state


def save_state_conditioned_checkpoint(
    path: str,
    peft_model: nn.Module,
    dynamics: nn.Module,
    patched: Dict[str, nn.Module],
    rul_head: nn.Module,
    config: TrainConfig,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    gate_state = {}
    for name, module in patched.items():
        gate = getattr(module, "_state_gate_projection", None)
        if gate is not None:
            gate_state[name] = {k: v.detach().cpu() for k, v in gate.state_dict().items()}
    payload = {
        "peft_lora_state_dict": extract_lora_state_dict(peft_model),
        "dynamics_state_dict": {k: v.detach().cpu() for k, v in dynamics.state_dict().items()},
        "gate_state_dict": gate_state,
        "rul_head_state_dict": {k: v.detach().cpu() for k, v in rul_head.state_dict().items()},
        "meta": {
            "format": "state_conditioned_lora_v1",
            "feature_names": FEATURE_NAMES,
            "config": asdict(config),
        },
    }
    torch.save(payload, path)
    print(f"State-conditioned checkpoint saved: {path}")


class EpochSnapshotCallback(TrainerCallback):
    def __init__(self, save_dir: str, tokenizer, config: TrainConfig):
        self.save_dir = save_dir
        self.tokenizer = tokenizer
        self.config_values = config
        self.done: set[str] = set()

    def _snapshot(self, model: StateConditionedLoRAWrapper, tag: str) -> None:
        if tag in self.done:
            return
        self.done.add(tag)
        snapshot_dir = os.path.join(self.save_dir, tag)
        adapter_dir = os.path.join(snapshot_dir, "adapter_last")
        os.makedirs(adapter_dir, exist_ok=True)
        model.base.save_pretrained(adapter_dir)
        self.tokenizer.save_pretrained(snapshot_dir)
        save_state_conditioned_checkpoint(
            os.path.join(snapshot_dir, "state_conditioned_adapter.pt"),
            model.base,
            model.dynamics,
            model.patched_modules,
            model.rul_head,
            self.config_values,
        )

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(round(float(state.epoch or 0)))
        if epoch > 0 and epoch in self.config_values.snapshot_epochs:
            self._snapshot(kwargs["model"], f"epoch{epoch}")

    def on_train_end(self, args, state, control, **kwargs):
        if self.config_values.save_last_snapshot:
            self._snapshot(kwargs["model"], "last")


class LossHistoryCallback(TrainerCallback):
    def __init__(self, csv_path: str, every: int):
        self.csv_path = csv_path
        self.every = every
        self.rows: List[Dict[str, Any]] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "loss" in logs and (state.global_step == 1 or state.global_step % self.every == 0):
            self.rows.append(
                {
                    "step": int(state.global_step),
                    "loss": float(logs["loss"]),
                    "learning_rate": float(logs.get("learning_rate", np.nan)),
                }
            )

    def on_train_end(self, args, state, control, **kwargs):
        if not self.rows:
            return
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        df = pd.DataFrame(self.rows)
        df.to_csv(self.csv_path, index=False)
        plt.figure(figsize=(7, 4))
        plt.plot(df["step"], df["loss"])
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.tight_layout()
        plt.savefig(os.path.splitext(self.csv_path)[0] + ".png", dpi=150)
        plt.close()


def train_group(group_key: str, folders: List[str], tokenizer, config: TrainConfig) -> None:
    save_dir = os.path.join(config.output_dir, f"group_{group_key}")
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as fp:
        json.dump(asdict(config), fp, indent=2)

    dataset = RulJsonlDataset(folders, tokenizer, config)
    collator = LeftPadCollator(tokenizer.pad_token_id)
    dtype = preferred_compute_dtype()
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        quantization_config=bnb_config if config.load_in_4bit else None,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    base_model.config.use_cache = False
    if config.load_in_4bit:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(config.lora_targets),
    )
    peft_model = get_peft_model(base_model, lora_config)
    peft_model.print_trainable_parameters()

    patched = patch_lora_output_gating(peft_model, config.dynamics_state_dim, config.lora_targets)
    if not patched:
        raise RuntimeError("No LoRA modules were patched. Check --lora-targets.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dynamics = DegradationDynamics(config.dynamics_input_dim, config.dynamics_state_dim, config.dynamics_hidden_dim).to(device)
    hidden_size = infer_hidden_size(peft_model, tokenizer)
    model = StateConditionedLoRAWrapper(peft_model, dynamics, patched, hidden_size, config)

    steps_per_epoch = math.ceil(len(dataset) / max(1, config.batch_size * config.grad_accum))
    print(f"Training group={group_key}, samples={len(dataset)}, steps_per_epoch~={steps_per_epoch}")

    training_args = TrainingArguments(
        output_dir=save_dir,
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.grad_accum,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        logging_strategy="steps",
        logging_steps=config.log_every,
        report_to=[],
        save_strategy="no",
        fp16=(not (torch.cuda.is_available() and torch.cuda.is_bf16_supported())),
        bf16=(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        dataloader_pin_memory=True,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        optim="paged_adamw_32bit" if config.load_in_4bit else "adamw_torch",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        callbacks=[
            LossHistoryCallback(os.path.join(save_dir, "history_train.csv"), config.log_every),
            EpochSnapshotCallback(save_dir, tokenizer, config),
        ],
    )
    trainer.train()

    adapter_dir = os.path.join(save_dir, "adapter_last")
    os.makedirs(adapter_dir, exist_ok=True)
    peft_model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(save_dir)
    save_state_conditioned_checkpoint(
        os.path.join(save_dir, "state_conditioned_adapter.pt"),
        peft_model,
        dynamics,
        patched,
        model.rul_head,
        config,
    )

    del model, peft_model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    config = parse_args()
    os.makedirs(config.output_dir, exist_ok=True)
    setup_seed(config.seed)

    tokenizer = AutoTokenizer.from_pretrained(config.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    tokenizer.model_max_length = config.max_len

    groups = group_bearing_folders(config.train_root)
    if not groups:
        raise RuntimeError(f"No Bearing* folders found in {config.train_root}")

    if config.merge_all_bearings:
        folders = [folder for group in groups.values() for folder in group]
        train_group("All", folders, tokenizer, config)
    else:
        for group_key, folders in sorted(groups.items()):
            train_group(group_key, folders, tokenizer, config)


if __name__ == "__main__":
    main()
