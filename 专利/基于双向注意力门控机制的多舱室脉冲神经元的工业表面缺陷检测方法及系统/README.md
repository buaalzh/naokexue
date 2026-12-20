# 基于双向注意力门控机制的多舱室脉冲神经元的工业表面缺陷检测方法及系统

本项目基于 MC-DCSNN 论文项目的双路卷积、三舱室积分和稠密连接结构，按专利正文中的动力学方程和具体实施方式实现工业表面图像的缺陷类别识别。支持 NEU-CLS 平铺图像目录和 X-SDD 类别子目录。

## 模型

输入为归一化灰度图像，默认大小为 64×64。静态编码层依次执行 3×3 卷积、批归一化、最大池化和 LIF 发放；只计算一次二值特征图，在 10 个时间步复用。随后通过 5 个三舱室稠密块，初始通道数和每块增长通道数均为 16。

每个稠密块的基底路径为 3×3 卷积与批归一化，顶端路径为 1×1 卷积与批归一化，使用普通卷积。1×1 路径在各空间位置混合通道信息。三舱室节点采用以下更新式：

```text
V_b[t] = (1 - 1/tau_b) * V_b[t-1] + I_b[t]
V_a[t] = (1 - 1/tau_a) * V_a[t-1] + I_a[t]
G[t]   = 2 * sigmoid(alpha * V_a[t])
V_s[t] = (1 - 1/tau_s) * V_s[t-1] + V_b[t] * G[t]
S[t]   = Heaviside(V_s[t] - threshold)
V_s[t] = V_s[t] * (1 - S[t])
```

`alpha` 是各稠密块独立的可学习标量，初值为 1；三个膜时间常数分别配置，默认均为 2，三舱室发放阈值为 1.5。发放仅复位胞体，树突继续积分。硬复位在反向传播时使用分离的发放值；脉冲发放的代理梯度为 `sigmoid(H) * (1 - sigmoid(H))`，斜率参数为 1。门控大于 1 时增强基底电位，小于 1 时抑制；对应区域的语义由训练学习得到。

稠密块将输出脉冲与输入沿通道维拼接。过渡层由批归一化、LIF、1×1 通道压缩卷积和平均池化组成。分类头为全局平均池化、展平、Dropout、小型线性类别映射和 LIF。普通 LIF 也使用硬复位，采用 `V[t] = (1 - 1/tau) * V[t-1] + I[t]`，阈值为 1。

专利正文对分类头同时出现“替代全连接分类层”与“接入一小型全连接层”的表述。本项目采用具体实施方式中的 GAP 后小型类别映射：空间特征先经无参数的 GAP 压缩，再映射到类别数。GAP 本身没有参数，类别映射仍有参数。默认 6 类模型共 43,995 个参数，7 类模型共 44,044 个参数。

网络输出形状为 `[T, B, 类别数]`，推理按时间平均发放率取最大类别。每个批次前后自动清空神经元状态。当前输出为图像级类别，不包含缺陷框或像素掩码。

## 环境

使用 Python 3.10 或以上版本，先安装与设备匹配的 PyTorch、Torchvision，再安装项目依赖：

```powershell
python -m pip install -r requirements.txt
```

运行时通过 `--device auto` 自动选择 CUDA 或 CPU，也可指定 `--device cpu`、`--device cuda` 或具体 CUDA 设备。

## 数据

NEU-CLS 使用平铺图像目录，类别从文件名前缀提取，例如 `Cr_1.bmp`、`In_1.bmp`、`Pa_1.bmp`、`PS_1.bmp`、`RS_1.bmp`、`Sc_1.bmp`。类别名统一转为小写，并排序生成索引。

X-SDD 使用按类别组织的目录：

```text
X-SDD/
  class_a/
    001.jpg
  class_b/
    001.jpg
```

类别数从数据自动确定。支持 BMP、PNG、JPEG 和 TIFF。类别映射、相对文件路径及划分索引随权重保存。评估会核对这些记录，数据可以整体迁移到另一个根目录；图像内容应保持不变。

训练、验证和测试默认按类别分层划分为约 60%、20%、20%，样本数取整可能使比例略有变化。每类必须有足够样本使三个集合均包含该类别；无法满足时程序报错。训练使用水平和垂直随机翻转，验证和测试仅执行确定性预处理。X-SDD 仅在训练集上采用类别逆频率加权采样。归一化将像素映射到 `[-1, 1]`。

## 训练

在本项目根目录执行，数据路径替换为实际目录：

```powershell
python train.py --dataset neu-cls --data-root "E:\datasets\NEU-CLS" --output "runs\neu-cls"
python train.py --dataset xsdd --data-root "E:\datasets\X-SDD" --output "runs\xsdd"
```

默认采用 Adam、学习率 0.001、批大小 32、随机种子 42 和余弦退火；NEU-CLS 训练 70 轮，X-SDD 训练 100 轮。可通过 `--config` 载入配置，通过 `--epochs`、`--batch-size`、`--image-size`、`--seed` 覆盖对应设置；`--workers` 默认 0，兼容 Windows。配置中的 `model` 字段控制时间步数、通道数、稠密块数、时间常数、阈值和 Dropout。

训练损失使用时间脉冲计数上的交叉熵，并在时间维度执行反向传播。每轮仅根据验证准确率选择 `best.pt`，完整训练结束后用最佳权重评估一次测试集。输出目录必须为空，避免覆盖已有实验。

训练生成 `best.pt`、`last.pt`、`config.json`、`split.json`、`history.csv` 和 `test_metrics.json`。权重包含结构配置、类别映射、数据划分、图像大小及训练轮次。`last.pt` 用于保存最终权重，不包含断点续训所需的优化器状态。

## 评估与推理

```powershell
python evaluate.py --checkpoint "runs\neu-cls\best.pt" --dataset neu-cls --data-root "E:\datasets\NEU-CLS" --output "outputs\neu-cls-test.json"
python predict.py --checkpoint "runs\neu-cls\best.pt" --input "E:\images\sample.bmp"
python predict.py --checkpoint "runs\xsdd\best.pt" --input "E:\images" --batch-size 32 --output "outputs\predictions.json"
```

评估默认使用权重记录的测试集，`--split val` 可切换到验证集。报告准确率、宏精确率、宏召回率、宏 F1、混淆矩阵、参数量和脉冲发放率，比例指标范围为 `[0, 1]`。发放率按神经元和时间步加权统计，编码层复用的脉冲按逻辑上的 T 次计数；该值不等同于硬件能耗。

推理结果包含类别、各类别发放率、并列最高的候选类别及是否全部静默。并列时按固定类别索引取第一个，`silent` 和 `tied_classes` 可用于上层复核；发放率不作为校准后的概率。

## 验证

```powershell
python -B -m unittest discover -s tests -v
```

测试覆盖三舱室逐步动力学、门控增强与抑制、硬复位、代理梯度、跨时间梯度、静态编码复用、稠密连接、批次状态隔离、可变批大小、CUDA 前后向、分层划分和权重保存加载。

完整数据集的识别效果需要重新训练后报告。论文项目的历史权重和指标不属于本实现的验证结果，项目不附带训练数据或预训练权重。
