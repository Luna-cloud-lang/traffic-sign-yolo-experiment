# traffic-sign-yolo-experiment
基于改进YOLO的交通标志目标检测系统设计与实现
基于 YOLOv8n 的**轻量化交通标志检测**课程作业项目。在 GTSDB（German Traffic Sign Detection Benchmark）数据集上，通过本组自主设计的三项轻量化改进，在保持检测精度的同时显著降低模型参数量与计算量。

## 一、本组自主设计内容（非开源项目直接搬运）

本项目基于开源框架 ultralytics（YOLOv8）进行**定制化改进开发**，自主设计与实现的内容如下：

| 改进点 | 位置 | 说明 |
|---|---|---|
| 改进一：GhostConvECA 模块 | `models/ghost_eca.py` | Ghost 卷积（廉价线性变换生成幻影特征图，参数量约降 50%）+ ECA 通道注意力（补偿轻量化带来的通道信息损失），替换骨干与颈部全部下采样卷积 |
| 改进二：LWHead 轻量检测头 | `models/lw_head.py` | 3x3 卷积全部换为 1x1，且三个检测尺度共享同一组中间层参数，检测头参数量大幅下降 |
| 改进三：WIoU v3 损失 | `utils/wiou.py` | 动态非单调聚焦系数，对低质量样本（小目标、模糊标志）自适应降低梯度权重，缓解小目标定位误差放大问题 |
| 消融实验 | `scripts/ablation.py` | 5 组实验（基线 / 单改进 / 全改进）量化验证每个模块的有效性 |
| 数据管线 | `scripts/prepare_data.py` | GTSDB 原始标注（gt.txt 分号格式）自动转换为 YOLO 格式并按官方划分切分 |

模型结构定义见 `configs/lts_yolo.yaml`（改进一、二直接体现在网络结构中）。

## 二、环境要求

- Python 3.14（`torch>=2.9` 已提供官方支持）
- PyCharm（任意近期版本）
- 硬件：GPU 训练最佳（约 10 分钟/组）；纯 CPU 也可运行，建议将训练轮数调小（见下文）

## 三、PyCharm 运行步骤（完整复现）

### 1. 打开项目并配置解释器

1. PyCharm → File → Open → 选择本项目文件夹；
2. File → Settings → Project → Python Interpreter → Add Interpreter → 新建虚拟环境（Python 3.14）。

### 2. 安装依赖

在 PyCharm 底部 Terminal 中执行：

```bash
pip install -r requirements.txt
```

### 3. 获取数据集（GTSDB）

1. 访问 GTSDB 官方数据集下载页 https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html ，下载 **FullIJCNN2013.zip**（含 900 张图片与 gt.txt 标注）；
2. 解压到 `data/raw/` 目录，使目录结构为：

```
data/raw/FullIJCNN2013/
    ├── 00000.ppm ~ 00899.ppm
    └── gt.txt
```

### 4. 数据格式转换

```bash
python scripts/prepare_data.py --raw data/raw/FullIJCNN2013
```

输出：`datasets/gtsdb/{images,labels}/{train,val}`（训练 600 张 / 验证 300 张，官方划分）。

### 5. 训练

```bash
# 可先用 3 轮快速试跑，确认流程无报错
python scripts/train.py --model lts --weights yolov8n.pt --epochs 3

# 正式训练本组自主设计的 LTS-YOLO（改进一 + 改进二）
# --weights 加载 COCO 预训练权重中形状匹配的层（改进模块随机初始化），
# 与基线训练口径一致，保证对比公平
python scripts/train.py --model lts --weights yolov8n.pt --epochs 30

# 训练基线 YOLOv8n（用于对比）
python scripts/train.py --model baseline --epochs 30
```

- 训练轮数 30 与消融实验口径一致，保证报告对比公平；已内置 `patience=20`，验证指标长期不提升会自动提前停止；
- 设备自动检测：有 GPU 用 GPU，无 GPU 用 CPU，无需手动传 `--device`；
- 最优权重与训练曲线保存在 `runs/train/<实验名>/`；
- `--wiou` 开关（WIoU v3 损失）为实验性功能，损失尺度未与官方 CIoU 对齐，默认不启用。

### 6. 评估

```bash
python scripts/val.py --weights runs/train/train/weights/best.pt
```

输出参数量（Params）、计算量（GFLOPs）、mAP@0.5、mAP@0.5:0.95。

### 7. 推理（图片 / 视频 / 摄像头）

```bash
python scripts/detect.py --weights runs/train/train/weights/best.pt --source datasets/gtsdb/images/val
python scripts/detect.py --weights runs/train/train/weights/best.pt --source 你的图片.jpg
python scripts/detect.py --weights runs/train/train/weights/best.pt --source 0   # 摄像头
```

可视化结果保存在 `runs/detect/predict/`。

### 8. 消融实验（复现报告中的对比表）

```bash
python scripts/ablation.py --exps ghost_eca --epochs 30
```

消融组与基线、LTS-YOLO 主模型均加载 COCO 预训练权重（形状匹配层），口径公平。结果自动写入 `runs/ablation/ablation_results.csv`；基线与 LTS-YOLO 的指标由 `val.py` 评估对应权重获得，三者合并即为报告对比表。

> 说明：受训练资源限制，改进二（LWHead 轻量检测头）与改进三（WIoU 损失）未做单独消融组，其有效性体现在完整 LTS-YOLO 与基线的对比中。

## 四、预期实验结果

在 GTSDB、640 分辨率、相同训练配置下，典型结果趋势（具体数值随训练环境略有浮动）：

| 模型 | 参数量 (M) | GFLOPs | mAP@0.5 |
|---|---|---|---|
| YOLOv8n（基线） | ~3.15 | ~8.7 | 基准值 |
| LTS-YOLO（本组） | 明显下降 | 明显下降 | 与基线持平或略优 |

复现时请以 `runs/ablation/ablation_results.csv` 中的实际数值为准。

## 五、目录结构

```
├── README.md                 # 本文件
├── requirements.txt          # 依赖清单
├── configs/
│   ├── lts_yolo.yaml         # 自主设计的模型结构（改进一、二）
│   └── gtsdb.yaml            # 数据集配置（43 类交通标志）
├── models/                   # 自主改进模块
│   ├── ghost_eca.py          # 改进一：GhostConvECA
│   ├── lw_head.py            # 改进二：LWHead
│   └── register.py           # 模块注册到 ultralytics
├── utils/
│   └── wiou.py               # 改进三：WIoU v3 损失
├── scripts/
│   ├── prepare_data.py       # GTSDB -> YOLO 格式
│   ├── train.py              # 训练（--model lts/baseline）
│   ├── val.py                # 评估（mAP/参数量/GFLOPs）
│   ├── detect.py             # 推理可视化
│   └── ablation.py           # 消融实验（5 组）
├── data/raw/                 # 放置 GTSDB 原始数据（需手动下载）
├── datasets/                 # prepare_data.py 生成
└── runs/                     # 训练/推理/消融输出
```
