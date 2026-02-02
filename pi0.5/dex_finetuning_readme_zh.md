# DEX 微调指南

完成安装后（参见主 [README.md](README.md)），您可以使用 LoRA（低内存）或完整微调在 DEX 数据集上微调 π₀.₅ 模型。

## 配置数据集路径

在使用配置之前，请确保在 `src/openpi/training/config.py` 中修改以下路径以匹配您的数据集位置：

- **`lerobot_root`**: LeRobot 数据集的根目录路径
  - 例如：`lerobot_root="/home/richtech/datas/lerobot"`
  
- **`assets_dir`**: 资产目录路径（用于存储归一化统计等）
  - 例如：`assets_dir="/home/richtech/datas"`
  
- **`asset_id`**: 资产 ID（用于标识特定的数据集资产）
  - 例如：`asset_id="lerobot"`

在 `pi05_dex_finetune` 和 `pi05_dex_lora_finetune` 配置中，这些路径位于 `LeRobotDexDataConfig` 的 `base_config` 和 `assets` 参数中。根据您的实际数据集位置修改这些路径。

## 步骤 1：计算归一化统计

在训练之前，您需要为数据集计算归一化统计。这将生成训练所需的 `norm_stats.json`：

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_dex_finetune
```

或用于 LoRA 微调：
```bash
uv run scripts/compute_norm_stats.py --config-name pi05_dex_lora_finetune
```

## 步骤 2：LoRA 微调（推荐，内存需求较低）

LoRA 微调需要 **>22.5 GB GPU 内存**，仅训练适配器层，使其更快且更节省内存。

```bash
uv run scripts/train.py pi05_dex_lora_finetune --exp_name my_lora_run
```

或使用 PyTorch：
```bash
uv run scripts/train_pytorch.py pi05_dex_lora_finetune --exp_name my_lora_run
```

## 步骤 3：完整微调

完整微调需要 **>70 GB GPU 内存**，训练所有模型参数。如果您有足够的 GPU 内存并希望获得最佳性能，请使用此方法。

```bash
uv run scripts/train.py pi05_dex_finetune --exp_name my_full_run
```

或使用 PyTorch：
```bash
uv run scripts/train_pytorch.py pi05_dex_finetune --exp_name my_full_run
```

## 步骤 4：运行推理

训练完成后，启动策略服务器以运行推理。将 `<exp_name>` 和 `<step>` 替换为您的实际实验名称和检查点步数（例如，20000）：

**对于 LoRA 微调模型：**
```bash
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_dex_lora_finetune --policy.dir=checkpoints/pi05_dex_lora_finetune/<exp_name>/<step>
```

**对于完整微调模型：**
```bash
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_dex_finetune --policy.dir=checkpoints/pi05_dex_finetune/<exp_name>/<step>
```

服务器将在端口 8000（默认）上监听并等待观察数据。您可以从机器人运行时或评估脚本中查询它。

您可以通过命令行参数覆盖任何参数。有关详细信息，请参阅 `src/openpi/training/config.py` 中的配置。

