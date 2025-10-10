# Scripts 使用说明

## 训练脚本

### Stage 1: 粗粒度预训练
使用 MERR 粗粒度数据集（28,618 样本）进行多模态情绪识别和推理训练。

```bash
bash scripts/train_stage1.sh
# 或使用指定 GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc-per-node 4 train.py \
    --cfg-path train_configs/Emotion-LLaMA_finetune.yaml
```

### Stage 2: 精细调优
使用 MERR 精细标注数据（4,487 样本）进行第二阶段调优。

```bash
bash scripts/train_stage2.sh
# 或使用指定 GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc-per-node 4 train.py \
    --cfg-path train_configs/minigptv2_tuning_stage_2.yaml
```

### DFEW 数据集训练
```bash
bash scripts/train_dfew.sh
```

## 评估脚本

### MER2023 数据集评估
评估 F1 分数：
```bash
bash scripts/mer2023_test.sh
# 或直接运行
torchrun --nproc-per-node 1 eval_emotion.py \
    --cfg-path eval_configs/eval_emotion.yaml
```

### EMER 数据集评估
评估 Clue Overlap 和 Label Overlap：
```bash
bash scripts/emer_test.sh
# 或直接运行
torchrun --nproc-per-node 1 eval_emotion_EMER.py \
    --cfg-path eval_configs/eval_emotion_EMER.yaml
```

### DFEW 数据集评估
```bash
bash scripts/dfew.sh
```

## 情绪冲突分析

### 情绪冲突检测
```bash
python scripts/emotional_conflict.py
python scripts/emotional_conflict2.py
```

### 模态主导性分析
```bash
python scripts/video_dominance.py
python scripts/audio_dominance.py  # 如果存在
```

## 推理脚本

### 批量推理
```bash
bash scripts/v1_inference.sh
```

## 辅助工具

### 文件列表获取
```bash
python scripts/get_file.py
```

## 配置说明

训练和评估脚本通过 YAML 配置文件控制，配置文件位于：
- `train_configs/` - 训练配置
- `eval_configs/` - 评估配置

可根据需要修改配置文件中的路径、超参数等设置。

