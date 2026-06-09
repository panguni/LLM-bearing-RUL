# State-Conditioned LoRA Framework for RUL Prediction

This repository provides a clean public template for sequence-to-one Remaining Useful Life (RUL) prediction using state-conditioned LoRA.

The framework is designed for dual-channel bearing vibration features. Each time step contains horizontal and vertical feature dictionaries. A lightweight dynamics encoder converts the numerical feature sequence into a degradation state vector. This state vector is then used to gate LoRA outputs inside selected transformer projection modules.

## Repository structure

```text
.
├── finetune_state_conditioned_lora.py
├── infer_state_conditioned_lora.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Method overview

```text
Dual-channel feature sequence
        ↓
Prompt construction for causal LM
        ↓
Numerical sequence encoder
        ↓
Degradation state vector
        ↓
State-conditioned LoRA output gating
        ↓
Text output: RUL=<value>
        ↓
Optional auxiliary RUL regression loss
```

## Expected data format

```text
data/train/
├── Bearing1_1/
│   ├── Bearing1_1_horiz.jsonl
│   └── Bearing1_1_vert.jsonl
└── Bearing1_2/
    ├── Bearing1_2_horiz.jsonl
    └── Bearing1_2_vert.jsonl
```

Each JSONL row should look like this:

```json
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
```

For test files, `output` is optional. If the file contains line-by-line time steps, the framework estimates a simple linear ground-truth RUL from the total number of rows.

## Fine-tuning

```bash
python finetune_state_conditioned_lora.py \
  --base-model path/to/base-causal-lm \
  --train-root data/train \
  --output-dir outputs/state_conditioned_lora \
  --epochs 10 \
  --batch-size 4 \
  --grad-accum 8 \
  --seq-max-steps 10 \
  --lora-targets q_proj,k_proj \
  --dynamics-state-dim 64 \
  --dynamics-hidden-dim 128 \
  --snapshot-epochs 10
```

The training script saves:

```text
outputs/state_conditioned_lora/group_All/
├── adapter_last/
├── state_conditioned_adapter.pt
├── config.json
├── history_train.csv
├── history_train.png
└── last/
    ├── adapter_last/
    └── state_conditioned_adapter.pt
```

The `state_conditioned_adapter.pt` file stores:

- LoRA adapter weights
- Dynamics encoder weights
- Per-module gate projection weights
- Auxiliary RUL head weights
- Reproducible framework metadata

## Inference

```bash
python infer_state_conditioned_lora.py \
  --base-model path/to/base-causal-lm \
  --test-root data/test \
  --checkpoint-root outputs/state_conditioned_lora \
  --output-dir outputs/inference \
  --group-key All \
  --epochs last \
  --seq-max-steps 10 \
  --lora-targets q_proj,k_proj \
  --dynamics-state-dim 64 \
  --dynamics-hidden-dim 128
```

The inference script saves:

```text
outputs/inference/
├── summary_all_rows.csv
├── summary_all_rows.json
└── T0p4_P0p8/group_All_last/Bearing*/
    ├── rul_observed_full_raw.csv
    ├── obs_perstep.jsonl
    ├── metrics_raw.json
    ├── metrics_norm.json
    ├── plot_rul_raw_min.png
    └── plot_rul_norm_min.png
```

## Notes

- This template intentionally avoids private paths, project-specific model names, and local experiment identifiers.
- The base model is supplied at runtime with `--base-model`.
- The method is model-family agnostic as long as the selected LoRA target modules exist in the base model.
- Keep datasets, checkpoints, and large model files out of Git.
