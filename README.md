# Flickr30k 图像描述系统工程代码

本工程用于课程报告题目《图像描述系统的设计与分析》。代码包含：

1. CNN + LSTM baseline 图像描述模型；
2. CNN + Attention + LSTM 改进模型；
3. Flickr30k 数据集读取、词表构建、训练/验证/测试划分；
4. BLEU-1/2/3/4、METEOR、ROUGE-L、CIDEr 多指标评估；
5. 测试阶段至少 10 张图像描述样例展示；
6. baseline 与 attention 模型结果对比图。

## 目录放置方式

建议将本工程文件放在你的 PyCharm 工程目录：

```text
D:\Software\PyCharm\Project_Deep Learning\Course Final Project
```

并保证数据集为：

```text
Course Final Project
├─ Flickr30k
│  ├─ Flickr30k-images
│  │  ├─ 1000092795.jpg
│  │  └─ ...
│  └─ captions.txt
├─ train.py
├─ evaluate.py
├─ generate_examples.py
├─ compare_models.py
└─ src
```

你的 `captions.txt` 格式应为：

```csv
image,caption
1000092795.jpg, Two young guys with shaggy hair look at their hands while hanging out in the yard .
1000092795.jpg," Two young , White males are outside near many bushes ."
```

## 安装依赖

进入工程目录后执行：

```bash
pip install -r requirements.txt
```

如果使用 conda 环境，请先激活你的环境。

## 训练 baseline 模型

```bash
python train.py --model baseline --epochs 20 --batch-size 64
```

训练结果会保存到：

```text
outputs/baseline
```

## 训练改进模型 Attention

```bash
python train.py --model attention --epochs 20 --batch-size 64
```

训练结果会保存到：

```text
outputs/attention
```

## 评估模型

baseline：

```bash
python evaluate.py --checkpoint outputs/baseline/best_model.pth --model baseline
```

attention：

```bash
python evaluate.py --checkpoint outputs/attention/best_model.pth --model attention
```

评估输出包括：

```text
metrics.json
predictions.csv
metrics_bar.png
caption_examples_grid.png
caption_examples.txt
```

## 展示至少 10 张测试图片描述

```bash
python generate_examples.py --checkpoint outputs/attention/best_model.pth --model attention --num-examples 10
```

输出：

```text
outputs/attention/examples_10.png
outputs/attention/examples_10.txt
```

## 对比 baseline 与 attention 模型

两个模型都评估完后执行：

```bash
python compare_models.py --baseline outputs/baseline/eval/metrics.json --improved outputs/attention/eval/metrics.json
```

输出：

```text
outputs/model_comparison.png
outputs/model_comparison.csv
```

## 推荐实验流程

```bash
python train.py --model baseline --epochs 20 --batch-size 64
python evaluate.py --checkpoint outputs/baseline/best_model.pth --model baseline

python train.py --model attention --epochs 20 --batch-size 64
python evaluate.py --checkpoint outputs/attention/best_model.pth --model attention

python generate_examples.py --checkpoint outputs/attention/best_model.pth --model attention --num-examples 10
python compare_models.py --baseline outputs/baseline/eval/metrics.json --improved outputs/attention/eval/metrics.json
```

## 说明

- 默认使用 `Flickr30k/Flickr30k-images` 和 `Flickr30k/captions.txt`。
- 代码默认 `--pretrained false`，不需要联网下载 ResNet 权重。如果你本机能联网或已经缓存 torchvision 权重，可以加 `--pretrained true`，通常效果更好。
- 数据集较大，CPU 训练会比较慢；建议使用 GPU。
- 课程报告中可以把 baseline 作为基础模型，把 attention 模型作为改进模型。
