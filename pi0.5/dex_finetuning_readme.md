# DEX Finetuning Guide

After completing the installation (see main [README.md](README.md)), you can fine-tune the π₀.₅ model on your DEX dataset using either LoRA (low memory) or full finetuning.

## Step 1: Compute Normalization Statistics

Before training, you need to compute normalization statistics for your dataset. This generates `norm_stats.json` which is required for training:

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_dex_finetune
```

Or for LoRA finetuning:
```bash
uv run scripts/compute_norm_stats.py --config-name pi05_dex_lora_finetune
```

## Step 2: LoRA Finetuning (Recommended for Lower Memory)

LoRA finetuning requires **>22.5 GB GPU memory** and trains only adapter layers, making it faster and more memory-efficient.

```bash
uv run scripts/train.py pi05_dex_lora_finetune --exp_name my_lora_run
```

Or with PyTorch:
```bash
uv run scripts/train_pytorch.py pi05_dex_lora_finetune --exp_name my_lora_run
```

## Step 3: Full Finetuning

Full finetuning requires **>70 GB GPU memory** and trains all model parameters. Use this if you have sufficient GPU memory and want maximum performance.

```bash
uv run scripts/train.py pi05_dex_finetune --exp_name my_full_run
```

Or with PyTorch:
```bash
uv run scripts/train_pytorch.py pi05_dex_finetune --exp_name my_full_run
```

You can override any parameter via command-line arguments. See the config in `src/openpi/training/config.py` for details.

