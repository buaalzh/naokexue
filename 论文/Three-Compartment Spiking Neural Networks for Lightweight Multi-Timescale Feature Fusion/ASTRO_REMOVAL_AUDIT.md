# ASTRO Removal Audit

## 1. 修改过的文件

- `multicomp_cifar10/configs/cifar10_multicompartment_config.py`
- `multicomp_cifar10/configs/shd_multicompartment_config.py`
- `multicomp_cifar10/models/__init__.py`
- `multicomp_cifar10/models/cifar10_multicompartment_host.py`
- `multicomp_cifar10/models/shd_multicompartment_host.py`
- `train_cifar10_host.py`
- `train_shd_host.py`
- `evaluate_shd.py`
- `evaluate_cifar10_deployment.py`
- `README.md`
- `ASTRO_REMOVAL_AUDIT.md`
- `MULTICOMPARTMENT_BIO_AUDIT.md`

## 2. 删除的 astro 相关文件

- `multicomp_cifar10/models/astrocyte.py`
- `multicomp_cifar10/models/__pycache__/astrocyte.*`（若存在则已清理生成缓存）

## 3. 删除的 astro CLI 参数

### `train_cifar10_host.py`

- `--train_with_astro`
- `--eval_with_astro`
- `--no_eval_with_astro`
- `--astro_domain_size`
- `--astro_update_every`
- `--dt_astro_sub`
- `--astro_max_sub_dt`
- `--astro_w_spike`
- `--astro_w_dend`
- `--astro_w_ca`
- `--astro_tau_glu`
- `--astro_init_gain`
- `--astro_soma_scale`
- `--astro_tau_act`
- `--astro_beta_act`
- `--astro_act_scale`
- `--astro_ca_mix`
- `--astro_use_internal_proxies`
- `--astro_clamp_min`
- `--astro_clamp_max`
- `--astro_persist_across_batches`
- `--astro_warmup_epochs`
- `--astro_freeze_gain_epochs`
- `--astro_use_setpoint_during_training`
- `--astro_train_setpoint_momentum`
- `--astro_train_setpoint_init`

### `train_shd_host.py`

- 同上全部 `astro* / *_with_astro` 参数已删除

### `evaluate_shd.py`

- `--use_astro`

## 4. CIFAR-10 clean host 主路径是否保持不变

结论：是，clean host 主路径保持为原来的多仓室 host 主干，只删掉了 host 里的 astro 调制支路。

保留不变的主干元素：

- `ConvFeatureStem` 仍在 `multicomp_cifar10/models/cifar10_multicompartment_host.py:9`
- fast/slow 编码仍在 `multicomp_cifar10/models/cifar10_multicompartment_host.py:120-121`
- `W_in_fast / W_in_slow / W_rec / W_out` 仍在 `multicomp_cifar10/models/cifar10_multicompartment_host.py:77-80`
- `FullMultiCompartmentNeuron` 仍在 `multicomp_cifar10/models/cifar10_multicompartment_host.py:84`
- CIFAR-10 数据增强、损失、优化器、scheduler 仍在 `train_cifar10_host.py:45-52`, `train_cifar10_host.py:163-165`

实际发生的最小改动只有：

- 删除 `astro` 导入与实例化
- 删除 `astro_mod / m_soma` 调制分支
- 将 host 到神经元的输入恢复为直接传递：
- `I_ext_soma=I_fast + I_rec`
- `I_ext_dist=I_slow`

这对应 `multicomp_cifar10/models/cifar10_multicompartment_host.py:144-153`。

## 5. 是否确认以下内容仍然保留

- `ConvFeatureStem`：确认保留
- fast/slow encoding：确认保留
- `W_in_fast / W_in_slow / W_rec / W_out`：确认保留
- `FullMultiCompartmentNeuron`：确认保留
- CIFAR-10 clean host 主训练流程：确认保留

## 6. 是否确认不会影响指定命令的主干行为

结论：确认不会影响该命令的主干行为。

原因：

- 该命令本身不包含任何 astro 参数
- `train_cifar10_host.py` 中与该命令相关的非 astro 参数、默认值、数据增强、损失、优化器、scheduler 均未改动
- CIFAR-10 host 的前向主干仍然是：
- `ConvFeatureStem`
- fast/slow encoding
- `W_in_fast / W_in_slow / W_rec`
- `FullMultiCompartmentNeuron`
- `W_out` 读出

已完成的本地校验：

- `py_compile` 通过
- CPU 小批量 CIFAR-10 前向通过，输出形状正常

## 7. 风险点

结论：没有发现“会连带破坏 fresh clean host 训练”的直接风险点。

但有一个需要明确记录的兼容性风险：

- 旧版本 checkpoint 如果保存过 `astrocyte` 子模块参数，那么在当前无 astro 代码下做严格 `load_state_dict` 时，可能出现旧 checkpoint 与新模型结构不兼容的问题
- 这不会影响你后续按题述命令从头运行 `train_cifar10_host.py`
- 这主要影响“继续加载旧 astro 时代 checkpoint 做 resume / eval”这一类兼容性场景

另一个有意改动：

- `evaluate_cifar10_deployment.py` 已改为最小占位脚本，明确当前无 astro 版本不支持该评估；这不影响 `train_cifar10_host.py` 的 clean host 训练
