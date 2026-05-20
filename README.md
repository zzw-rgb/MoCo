# MoCo 图像分类项目

1. 第一阶段 `trainstage1.py`：无监督对比学习，训练 MoCo 的 `encoder_q`，并用动量更新 `encoder_k`。
2. 第二阶段 `trainstage2.py`：加载第一阶段的 `encoder_q` 权重，冻结 encoder，只训练一个线性分类层。
3. 测试与推理：`test.py` 用测试集评估，`main.py` 对单张图片或一个文件夹中的图片分类。

MoCo 和 SimCLR 的主要区别是：SimCLR 主要使用当前 batch 内的样本作为负样本，而 MoCo 会维护一个历史特征队列 `queue`，让当前 batch 的 query 可以和大量历史 key 做对比。这样即使 batch size 不大，也能得到较多负样本。

## 文件结构

请严格保持下面的目录结构，尤其是 `dataset/train` 和 `dataset/test` 下面的类别文件夹名称要一致。

```text
MoCo/
├── config.py                 # 全局配置：数据路径、权重路径、数据增强等
├── trainstage1.py            # 第一阶段：MoCo 无监督对比学习训练
├── trainstage2.py            # 第二阶段：监督线性分类训练
├── test.py                   # 测试集评估
├── main.py                   # 单张图片/文件夹批量推理
├── requirements.txt          # 项目依赖
├── README.md                 # 项目说明
├── dataset/
│   ├── train/
│   │   ├── butterfly/
│   │   ├── cow/
│   │   ├── elephant/
│   │   ├── sheep/
│   │   └── squirrel/
│   └── test/
│       ├── butterfly/
│       ├── cow/
│       ├── elephant/
│       ├── sheep/
│       └── squirrel/
├── model/
│   ├── __init__.py
│   └── MoCo.py               # MoCo 网络结构、动量编码器、负样本队列
├── utils/
│   ├── __init__.py
│   ├── loaddataset.py        # 第一阶段返回 query/key 两种随机增强视图
│   ├── run_utils.py          # runs 输出、best 权重、曲线图保存工具
│   └── showbyvisdom.py       # 训练曲线可视化
├── weights/                  # 保存当前训练的 best/latest 权重
└── runs/                     # 保存当前训练的结构、日志、曲线图和可选 checkpoint
```

## MoCo 代码学习路线

建议按下面顺序阅读代码：

1. `utils/loaddataset.py`

   `PreDataset` 会对同一张图片做两次随机增强，返回 `img_q` 和 `img_k`。它们是同一张原图的两个视图，因此构成正样本对。

2. `model/MoCo.py`

   `MoCoEncoder` 是基础编码器，由 ResNet50 特征提取器 `f` 和 projection head `g` 组成。

   `MoCoStage1` 是第一阶段核心，包含：

   - `encoder_q`：query encoder，正常反向传播更新。
   - `encoder_k`：key encoder，不直接反向传播，而是由 `encoder_q` 动量更新。
   - `queue`：保存历史 batch 的 key 特征，作为负样本。
   - `queue_ptr`：记录队列下一次写入位置。

   `MoCoStage2` 是第二阶段分类模型，保留 `encoder_q` 这个名字，是为了能直接加载第一阶段权重中的 `encoder_q.*` 参数。

3. `trainstage1.py`

   第一阶段每个 batch 的流程是：

   - `img_q` 输入 `encoder_q` 得到 query 特征 `q`。
   - `img_k` 输入动量更新后的 `encoder_k` 得到 key 特征 `k`。
   - 第 0 列 logits 是正样本相似度 `q·k`。
   - 后面所有列 logits 是 `q` 和队列中负样本的相似度。
   - 标签恒为 `0`，用 `CrossEntropyLoss` 让模型把正样本排在所有负样本前面。
   - 当前 batch 的 `k` 入队，最旧的 key 出队。

4. `trainstage2.py`

   第二阶段默认加载 `weights/model_stage1_best.pth`，只训练 `fc` 分类层。encoder 参数会被冻结，BatchNorm 也会保持 eval 状态，便于做线性评估。

## 环境安装

建议先创建虚拟环境，再安装依赖：

```powershell
pip install -r requirements.txt
```

如果需要使用 GPU，请确保安装的是 CUDA 版 `torch` 和 `torchvision`；否则程序会自动使用 CPU。

## 数据集要求

当前代码按 `ImageFolder` 格式读取数据：

- `dataset/train/类别名/图片文件`
- `dataset/test/类别名/图片文件`
- `train` 和 `test` 下的类别文件夹名称必须一致
- 支持常见图片格式，例如 `.jpg`、`.png`、`.jpeg`

类别顺序会自动从 `dataset/train` 的文件夹名读取，不需要在代码里手动写死。

## 训练流程

第一阶段训练 MoCo：

```powershell
python trainstage1.py --batch_size 64 --max_epoch 5
```

训练后会保存：

```text
weights/model_stage1_best.pth
weights/model_stage1_latest.pth
runs/stage1/model_structure.txt
runs/stage1/stage1_loss.png
runs/stage1/checkpoints/model_stage1_best.pth
```

第一阶段常用 MoCo 参数：

```powershell
python trainstage1.py --batch_size 64 --queue_size 4096 --momentum 0.999 --temperature 0.07
```

- `--queue_size`：负样本队列长度。队列越大，负样本越多，但占用显存/内存也更高。
- `--momentum`：`encoder_k` 的动量更新系数。常用值是 `0.999`。
- `--temperature`：InfoNCE 温度系数。常用值是 `0.07`。
- `--feature_dim`：projection head 输出维度，默认 `128`。

第二阶段训练分类器：

```powershell
python trainstage2.py --batch_size 64 --max_epoch 5
```

默认会加载 `weights/model_stage1_best.pth`，训练后保存：

```text
weights/model_stage2_best.pth
weights/model_stage2_latest.pth
runs/stage2/model_structure.txt
runs/stage2/stage2_loss.png
runs/stage2/checkpoints/model_stage2_best.pth
```

每次重新运行 `trainstage1.py` 会覆盖 `runs/stage1`，重新运行 `trainstage2.py` 会覆盖 `runs/stage2`。`weights` 目录中的 best/latest 也会被当前这次训练结果覆盖。

如果想从 `runs` 里选择模型，可以直接把 checkpoint 文件或 stage 目录传给 `--pre_model`：

```powershell
python trainstage2.py --pre_model runs/stage1
python test.py --pre_model runs/stage2
python test.py --pre_model runs/stage2/checkpoints/model_stage2_epoch5.pth
```

如果第一阶段修改过 `--feature_dim`，第二阶段、测试、推理都要传入相同的 `--feature_dim`。

## 测试

```powershell
python test.py --batch_size 128
```

默认加载：

```text
weights/model_stage2_best.pth
```

## 图片推理

```powershell
python main.py --input_path your_image.jpg --mode image
```

`main.py` 支持三种推理模式：

- `--mode image`：识别单张图片。
- `--mode folder`：识别一个文件夹下的图片。
- `--mode auto`：自动判断 `--input_path` 是图片还是文件夹，默认值。

也可以直接使用自动模式：

```powershell
python main.py --input_path your_image.jpg
```

批量识别文件夹中的图片：

```powershell
python main.py --input_path img_path --mode folder
```

如果文件夹中还有子文件夹，可以加 `--recursive` 递归查找图片：

```powershell
python main.py --input_path img_path --mode folder --recursive
```

如果只想在终端打印预测结果，不弹窗显示图片，可以加 `--no_show`：

```powershell
python main.py --input_path img_path --mode folder --no_show
```

如果想把标注后的结果图片保存到指定目录，可以使用 `--save_dir`：

```powershell
python main.py --input_path img_path --mode folder --save_dir result --no_show
```

如果权重文件不在默认位置，可以手动指定：

```powershell
python main.py --input_path your_image.jpg --pre_model weights/model_stage2_best.pth
```

旧参数 `--img_path` 仍然可以使用，效果和 `--input_path` 一样：

```powershell
python main.py --img_path your_image.jpg
```

## 常用参数

- `--batch_size`：每批图片数量，显存或内存不足时调小。
- `--max_epoch`：训练轮数。
- `--num_workers`：数据加载进程数。Windows 下默认是 `0`，确认稳定后可以适当调大。
- `--pre_model`：指定加载的模型权重路径。
- `--save_interval`：训练时每隔多少个 epoch 在 `runs/stage*/checkpoints` 额外保存一个编号 checkpoint，设为 `0` 可以关闭。
- `--eval_interval`：第二阶段每隔多少个 epoch 评估一次并挑选 best，默认每个 epoch 都评估。
- `--feature_dim`：projection head 输出维度，第一阶段、第二阶段、测试、推理需要一致。
- `--queue_size`：MoCo 负样本队列长度，只用于第一阶段。
- `--momentum`：key encoder 动量更新系数，只用于第一阶段。
- `--temperature`：InfoNCE 温度系数，只用于第一阶段。
- `--lr`：学习率。
- `--weight_decay`：权重衰减。
- `--input_path`：推理时指定待识别的图片或文件夹路径。
- `--img_path`：兼容旧版本的推理路径参数，推荐新代码使用 `--input_path`。
- `--mode`：推理模式，可选 `auto`、`image`、`folder`。
- `--recursive`：文件夹推理时递归查找子文件夹中的图片。
- `--save_dir`：保存推理后带文字标注的结果图片。
- `--no_show`：推理时不弹出 OpenCV 图片窗口，只打印预测结果。

## 注意事项

- 第一次跑第二阶段前，必须先跑第一阶段，否则找不到 `model_stage1_best.pth`。
- 第一次跑测试或图片推理前，必须先跑第二阶段，否则找不到 `model_stage2_best.pth`。
- 如果修改了类别文件夹，建议删除旧权重后重新训练，避免分类层维度不一致。
- 如果显存不足，优先调小 `--batch_size`；如果还不够，再调小 `--queue_size`。
- MoCo 的 `queue_size` 不要求等于 batch size，通常应明显大于 batch size。
- 训练日志和图片会写到 `runs/stage1`、`runs/stage2`，其中包括 `stage1_loss.png`、`stage2_loss.png`。
