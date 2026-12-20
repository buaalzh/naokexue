# SHD 最终复现实验命令

## 1. 说明

本文件整理的是 SHD 论文主线的关键可复现实验命令。

统一约定：

- 使用 `num_workers=0`
  - 原因是当前环境下 SHD `DataLoader` 多 worker 会出现 worker crash
- 不使用 `--amp`
  - 原因是当前环境中 AMP 曾出现 `nan` 梯度诊断
- 所有正式结果都从 `train_shd_host.py` 直接运行

## 2. 当前已完成且可直接复现的 host-only 主配置

这是当前已经完整完成 3-seed 的正式主配置：

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shd_main_host_all_seed0 `
  --epochs 40 `
  --batch_size 128 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 384 `
  --T 64 `
  --sample_duration_ms 1000 `
  --spike_encoding count `
  --input_frontend_type identity `
  --input_norm_type none `
  --readout_mode compartment_fusion `
  --compartment_fusion_state_mode all `
  --normalize_compartment_fusion_features `
  --shd_fast_input_scale 0.5 `
  --shd_slow_input_scale 0.5 `
  --no_eval_with_astro
```

对应 seed 变体：

- 把 `--seed 0` 改为 `1`
- 把 `--seed 0` 改为 `2`

## 3. 当前已完成且可直接复现的 spike-only astro 主配置

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shd_main_spike_all_seed0 `
  --epochs 40 `
  --batch_size 128 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 384 `
  --T 64 `
  --sample_duration_ms 1000 `
  --spike_encoding count `
  --input_frontend_type identity `
  --input_norm_type none `
  --readout_mode compartment_fusion `
  --compartment_fusion_state_mode all `
  --normalize_compartment_fusion_features `
  --shd_fast_input_scale 0.5 `
  --shd_slow_input_scale 0.5 `
  --train_with_astro
```

多 seed 时把 `--seed` 改为 `1` 或 `2`。

## 4. 当前已完成且可直接复现的 proxy astro 主配置

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shd_main_proxy_all_seed0 `
  --epochs 40 `
  --batch_size 128 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 384 `
  --T 64 `
  --sample_duration_ms 1000 `
  --spike_encoding count `
  --input_frontend_type identity `
  --input_norm_type none `
  --readout_mode compartment_fusion `
  --compartment_fusion_state_mode all `
  --normalize_compartment_fusion_features `
  --shd_fast_input_scale 0.5 `
  --shd_slow_input_scale 0.5 `
  --train_with_astro `
  --astro_use_internal_proxies
```

多 seed 时把 `--seed` 改为 `1` 或 `2`。

## 5. 已完成的 host-only 正式读出候选验证

这是已经完成 3-seed 验证的 `v_soma_only` 候选命令：

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shd_main_host_vsoma_seed0 `
  --epochs 40 `
  --batch_size 128 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 384 `
  --T 64 `
  --sample_duration_ms 1000 `
  --spike_encoding count `
  --input_frontend_type identity `
  --input_norm_type none `
  --readout_mode compartment_fusion `
  --compartment_fusion_state_mode v_soma_only `
  --normalize_compartment_fusion_features `
  --shd_fast_input_scale 0.5 `
  --shd_slow_input_scale 0.5 `
  --no_eval_with_astro
```

这条命令对应的 `v_soma_only` 候选已经完成 3-seed 验证，但当前均值仍未超过 `all`。

## 6. tiny-overfit 验证命令

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shd_compartment_fusion_tiny_overfit `
  --epochs 40 `
  --batch_size 64 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 256 `
  --train_subset_size 64 `
  --val_subset_size 64 `
  --test_subset_size 64 `
  --sample_duration_ms 1000 `
  --spike_encoding count `
  --input_frontend_type identity `
  --input_norm_type none `
  --readout_mode compartment_fusion `
  --compartment_fusion_state_mode all `
  --normalize_compartment_fusion_features `
  --shd_fast_input_scale 0.25 `
  --shd_slow_input_scale 0.25 `
  --no_eval_with_astro
```

## 7. 关键消融命令

### 7.1 `voltage_sum`

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shd_ablation_voltage_sum_seed0 `
  --epochs 20 `
  --batch_size 128 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 384 `
  --T 64 `
  --sample_duration_ms 1000 `
  --spike_encoding count `
  --input_frontend_type identity `
  --input_norm_type none `
  --readout_mode voltage_sum `
  --shd_fast_input_scale 0.5 `
  --shd_slow_input_scale 0.5 `
  --no_eval_with_astro
```

### 7.2 fusion normalization off

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shd_ablation_norm_off_seed0 `
  --epochs 20 `
  --batch_size 128 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 384 `
  --T 64 `
  --sample_duration_ms 1000 `
  --spike_encoding count `
  --input_frontend_type identity `
  --input_norm_type none `
  --readout_mode compartment_fusion `
  --compartment_fusion_state_mode all `
  --no_normalize_compartment_fusion_features `
  --shd_fast_input_scale 0.5 `
  --shd_slow_input_scale 0.5 `
  --no_eval_with_astro
```

### 7.3 scale `0.1 / 0.1`

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shd_ablation_scale01_seed0 `
  --epochs 20 `
  --batch_size 128 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 384 `
  --T 64 `
  --sample_duration_ms 1000 `
  --spike_encoding count `
  --input_frontend_type identity `
  --input_norm_type none `
  --readout_mode compartment_fusion `
  --compartment_fusion_state_mode all `
  --normalize_compartment_fusion_features `
  --shd_fast_input_scale 0.1 `
  --shd_slow_input_scale 0.1 `
  --no_eval_with_astro
```

### 7.4 状态来源消融

只需要替换：

- `--compartment_fusion_state_mode v_soma_only`
- `--compartment_fusion_state_mode v_dist_only`
- `--compartment_fusion_state_mode ca_only`
- `--compartment_fusion_state_mode spike_count_only`

其他参数保持与 host-only 主配置一致。

## 8. 扩展外围搜索命令

### 8.1 输入编码：`identity + binary`

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shdE_host_identity_binary_full_seed0 `
  --epochs 40 `
  --batch_size 128 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 384 `
  --T 64 `
  --sample_duration_ms 1000 `
  --spike_encoding binary `
  --input_frontend_type identity `
  --feature_dim 700 `
  --input_norm_type none `
  --readout_mode compartment_fusion `
  --compartment_fusion_state_mode all `
  --normalize_compartment_fusion_features `
  --shd_fast_input_scale 0.5 `
  --shd_slow_input_scale 0.5 `
  --no_eval_with_astro
```

### 8.2 时间离散化 short-run

固定 `T=64`、`identity + count + all-state`，分别比较：

- `--sample_duration_ms 1000`
- `--sample_duration_ms none`
- `--T 128 --sample_duration_ms 1000`
- `--T 128 --sample_duration_ms none`

示例：

```powershell
python -u .\train_shd_host.py `
  --data_root .\data `
  --save_dir .\runs\shdF_temporal_t064_adaptive_seed0 `
  --epochs 6 `
  --batch_size 128 `
  --num_workers 0 `
  --device cuda `
  --seed 0 `
  --hidden_dim 384 `
  --T 64 `
  --sample_duration_ms none `
  --train_subset_size 2048 `
  --val_subset_size 256 `
  --test_subset_size 256 `
  --spike_encoding count `
  --input_frontend_type identity `
  --feature_dim 700 `
  --input_norm_type none `
  --readout_mode compartment_fusion `
  --compartment_fusion_state_mode all `
  --normalize_compartment_fusion_features `
  --shd_fast_input_scale 0.5 `
  --shd_slow_input_scale 0.5 `
  --no_eval_with_astro
```

## 9. 目前的最终推荐命令状态

截至当前文档版本：

- 已完全跑实并可直接作为主结果复现命令的，是 `compartment_fusion(all)` 三条主线
- `v_soma_only` 已完成 3-seed 验证，但当前均值仍未超过 `all`
- 额外的前端、编码与时间离散化搜索没有带来更强的正式主配置，因此当前推荐命令仍保持第 2 节的 host-only 主配置
