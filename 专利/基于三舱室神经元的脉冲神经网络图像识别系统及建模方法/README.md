# 基于三舱室神经元的脉冲神经网络图像识别系统及建模方法

七层卷积提取空间特征，快速二值编码输入胞体，慢速累积编码输入远端树突。三舱室通过电耦合、Ca/CAN/NMDA 电流及 BAP 反馈进行时间展开，输出以可训练混合权重融合脉冲频率和归一化膜电压。隐藏脉冲使用 SuperSpike，输出和快路径使用 Sigmoid 代理梯度。

## 环境与运行

Python 3.10 或更新版本。安装与显卡兼容的 PyTorch 2.8.0 / torchvision 0.23.0，再运行 `pip install -r requirements.txt`。CPU 和 CUDA 均可用。

在项目根目录执行：

```powershell
python train.py --config configs/cifar10.json --data-root D:/datasets/cifar10 --output D:/experiments/patent_cifar10 --device cuda
python evaluate.py --checkpoint D:/experiments/patent_cifar10/best.pt --data-root D:/datasets/cifar10 --output D:/experiments/patent_cifar10/test.json --device cuda
python predict.py --checkpoint D:/experiments/patent_cifar10/best.pt --image D:/images/example.png
```

CIFAR-10 数据目录下应存在 `cifar-10-batches-py`。首次下载可在配置中显式设置 `data.download=true`。训练使用原训练集的 90%，另 10% 按类别固定划分验证集；最佳模型只按验证集选择。测试入口使用完整官方测试集，不把测试集用于训练选模。

`configs/cifar10_validation.json` 为短程验证配置（10轮，batch256，seed42）；`configs/cifar10.json` 为200轮训练配置。两者学习率调度周期不同，短程验证结果不代表已经完成200轮实验。

每轮保存 `last.pt`、按验证集选择的 `best.pt` 及 `history.json`。断点恢复需保持源码、配置、数据、输出目录、设备和 worker 数不变：

```powershell
python train.py --config configs/cifar10.json --data-root D:/datasets/cifar10 --output D:/experiments/patent_cifar10 --device cuda --resume D:/experiments/patent_cifar10/last.pt
```

`--stop-after 2` 可在保持原学习率调度的情况下于第二轮停止，供之后继续。恢复包含优化器、调度器、全部随机数状态和数据指纹。相同环境下可验证逐轮恢复一致性；跨硬件、软件版本不保证逐位一致。仅加载可信来源的本项目 checkpoint。

## 工业图像与灰度输入

配置 `configs/industrial_gray.json` 支持灰度工业图像分类。提供 `train/类别名/*.png`、`val/类别名/*.png`、`test/类别名/*.png` 三个独立划分，每个划分类别名必须一致。代码拒绝划分间内容完全相同的图像；同一工件或连续拍摄序列仍需自行按来源分组，避免近重复泄漏。按实际任务修改 `num_classes`、通道数及图像尺寸：

```powershell
python train.py --config configs/industrial_gray.json --data-root D:/datasets/surface_defects --output D:/experiments/patent_surface --device cuda
```

支持彩色、灰度和已经重建为常规图像的事件视觉数据。任务输出为类别，不包含缺陷框或像素分割。可选 `model.proximal_recurrence=true` 将有正负权重的局部循环电流送入近端树突；默认按具体实施方式保留胞体循环通路及近端电耦合。

## 数学实现约定

- 专利三条膜电位公式均按书面符号实现：远端 `+g_pd(Vp−Vd)`，近端 `+g_sp(Vs−Vp)+g_pd(Vp−Vd)`，胞体 `+g_sp/p(Vs−Vp)`。这些符号并非被动电缆电流的常用配对，不应混同为已验证的被动物理模型。
- 专利未定义 `N(rv)` 的具体函数；这里采用按单幅图像跨类别的 LayerNorm，参数随分类损失更新。`eta=sigmoid(mix_logit)` 初始化为 0.1，限制在 `[0.0001,0.9999]`，保证两路参与。
- 慢路径的 `W_in,s` 在文字中称为“发放阈值”，但给出的 `I_dist=W_in,s M_s` 是特征到电流的映射；这里按公式实现为可训练线性映射，不再加入原文没有给出的慢路径二值阈值。
- 专利未给出离子通道详细门控、全部常数、隐层规模、优化器及训练轮次。离子通道基础常数沿用原项目；默认特征维度384、六步展开，隐层768。默认 Euler 内部子步0.25 ms，保留原项目电压/门控限幅，HH 速率奇点采用连续极限值；BAP 满足 `B(t)=exp(-dt/tau_bap)B(t-1)+Z(t)`。
- 胞体阈值 −50 mV、硬复位 −65 mV、不应期2 ms；输出阈值0.05，软复位减去输出阈值。电压累积采用输出复位前电压。快路径训练均匀随机阈值，推理固定阈值0.5，慢路径保存连续累计状态，不强行二值化。

这些未由专利唯一指定的设置是可检查的工程选择。专利未包含实验数据或指标，配置不代表已经达到某个准确率。评估报告提供准确率、macro-F1、混淆矩阵及脉冲率；密集 CNN 和 GPU 时间展开的脉冲率不能等同于硬件能耗测量。

## 验证

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

测试覆盖独立方程计算、两类代理梯度、双路径闭式记忆、跨模块梯度、BAP/不应期/复位、状态隔离、灰度图和划分间重复数据拒绝。
