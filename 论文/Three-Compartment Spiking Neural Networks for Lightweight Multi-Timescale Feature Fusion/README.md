# Multi-Compartment Host-Only Version

当前版本是无 astro 的多仓室主干版本，只保留：

- CIFAR-10 clean host 主训练路径
- SHD 三仓室 host 主路径
- 三仓室神经元主动力学
- surrogate / reproducibility / dataset 主逻辑

当前版本明确不包含：

- astro / astrocyte 模块
- GG-DWAM
- deployment-time compensation
- CIFAR-10 astro deployment 评估

## 目录

```text
multicomp_cifar10_pkg - 2/
├─ multicomp_cifar10/
│  ├─ configs/
│  │  ├─ cifar10_multicompartment_config.py
│  │  └─ shd_multicompartment_config.py
│  ├─ models/
│  │  ├─ surrogate.py
│  │  ├─ compartment.py
│  │  ├─ cifar10_multicompartment_host.py
│  │  └─ shd_multicompartment_host.py
│  ├─ datasets/
│  └─ utils/
├─ train_cifar10_host.py
├─ train_shd_host.py
├─ evaluate_shd.py
├─ evaluate_cifar10_deployment.py
└─ README.md
```

## 环境

```bash
pip install torch torchvision tqdm numpy
```

## CIFAR-10 Clean Host

```powershell
python -u .\train_cifar10_host.py `
  --data_root .\data `
  --save_dir .\runs\c10_mc90_s2_t012 `
  --epochs 360 `
  --batch_size 128 `
  --T 6 `
  --feature_dim 384 `
  --hidden_dim 768 `
  --lr 5e-4 `
  --weight_decay 7e-4 `
  --dropout 0.05 `
  --label_smoothing 0.02 `
  --encoder_rate_scale 1.15 `
  --fast_bias 1.50 `
  --slow_bias 1.00 `
  --slow_alpha 0.15 `
  --tau_out 10.0 `
  --out_v_th 0.12 `
  --hybrid_spike_weight 0.00 `
  --seed 0 `
  --device cuda `
  --amp
```

## SHD Host

使用 `train_shd_host.py` 进行普通 SHD host 训练，使用 `evaluate_shd.py` 进行普通验证/测试评估。

## 说明

- `ConvFeatureStem` 保留不变。
- fast/slow encoding 保留不变。
- `W_in_fast / W_in_slow / W_rec / W_out` 保留不变。
- `FullMultiCompartmentNeuron` 保留不变。
- `evaluate_cifar10_deployment.py` 现在是最小占位脚本，用于明确提示当前版本不支持 astro deployment 评估。
